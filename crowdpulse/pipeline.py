"""The orchestrator: each stage takes the previous stage's output and
writes its own artefact, so any stage can be inspected or re-run alone.

    collect -> score -> align -> features -> validate -> forecast -> cards -> report
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

import pandas as pd

from . import demo, forecast_log
from .align import aggregate_news, aggregate_posts, assign_to_bars
from .config import Settings, secret
from .features import build_panel
from .model import HEADLINE, evaluate, final_forecast, placebo_test, walk_forward
from .news import finalize_news
from .sentiment import engine_agreement, score_news, score_posts
from .signals import build_cards

log = logging.getLogger(__name__)


@dataclass
class RunResult:
    mode: str
    now: pd.Timestamp
    since: pd.Timestamp
    posts: pd.DataFrame
    pending: pd.DataFrame
    news: pd.DataFrame
    bars: pd.DataFrame
    panel: pd.DataFrame
    preds: pd.DataFrame
    metrics: pd.DataFrame
    extra: dict
    forecast: pd.DataFrame
    coefs: pd.Series
    cards: pd.DataFrame
    lineage: dict = field(default_factory=dict)


def collect_live(settings: Settings, now, since):
    from .apify import ApifyClient
    from .news import fetch_news
    from .prices import fetch_prices
    from .sources import REGISTRY

    raw_dir = settings.data_dir / "raw"
    client = ApifyClient(secret("APIFY_TOKEN", required=True), raw_dir)
    frames, errors = [], []
    for ex in settings.exchanges.values():
        for src in ex.sources:
            try:
                df = REGISTRY[src].fetch(client, settings, ex, since)
                log.info("%s/%s: %d posts", ex.code, src, len(df))
                frames.append(df)
            except Exception as exc:  # one dead source shouldn't sink the run; it's reported instead
                log.error("%s/%s failed: %s", ex.code, src, exc)
                errors.append(f"{ex.code}/{src}: {exc}")
    posts = pd.concat([f for f in frames if len(f)], ignore_index=True) if frames else pd.DataFrame()

    exa_key = secret("EXA_API_KEY")
    if exa_key:
        news, exa_calls = fetch_news(settings, exa_key, since, raw_dir)
    else:
        log.warning("EXA_API_KEY not set - running without news sentiment")
        news, exa_calls = finalize_news(pd.DataFrame()), []
    hourly, index_bars, daily = fetch_prices(settings, now)
    lineage = {"apify_runs": client.runs, "exa_calls": exa_calls, "errors": errors}
    return hourly, index_bars, daily, posts, news, lineage


def run(settings: Settings, mode: str = "live", now=None) -> RunResult:
    now = pd.Timestamp(now or pd.Timestamp.now(tz="UTC")).floor("min")
    since = now - pd.Timedelta(days=settings["lookback_days"])
    log.info("mode=%s window %s -> %s", mode, since, now)

    if mode == "demo":
        hourly, index_bars, daily, posts, news = demo.generate(settings, now)
        news = finalize_news(news)
        lineage = {"apify_runs": [], "exa_calls": [], "errors": []}
    else:
        hourly, index_bars, daily, posts, news, lineage = collect_live(settings, now, since)
    if posts.empty or hourly.empty:
        raise RuntimeError("No posts or no prices collected - see the log above for which source failed.")

    cache = settings.data_dir / "cache"
    cache.mkdir(exist_ok=True)
    posts = score_posts(posts, settings, cache)
    news = score_news(news, settings, cache)
    lineage["sentiment_engine"] = settings["sentiment"]["engine"]
    lineage["engine_agreement"] = engine_agreement(posts)

    placed, pending = assign_to_bars(posts, hourly, "created_at")
    news_placed, _ = assign_to_bars(news, hourly, "published_at") if len(news) else (news, news)
    panel = build_panel(hourly, index_bars, aggregate_posts(placed), aggregate_news(news_placed), settings, since)

    m_cfg = settings["model"]
    preds = walk_forward(panel, m_cfg)
    metrics, extra = evaluate(preds, m_cfg)
    real_ic = float(metrics.set_index("model").loc[HEADLINE, "ic_spearman"])
    extra["placebo"] = placebo_test(panel, m_cfg, real_ic)
    forecast, coefs = final_forecast(panel, preds, m_cfg)
    cards = build_cards(settings, posts, pending, news, hourly, daily, forecast, now)

    out = settings.output_dir
    posts.to_csv(out / "posts_scored.csv", index=False)
    news.to_csv(out / "news_scored.csv", index=False)
    panel.to_csv(out / "model_table.csv", index=False)
    preds.to_csv(out / "walk_forward_predictions.csv", index=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    cards.drop(columns=["top_posts", "news_items"]).to_csv(out / "ticker_summary.csv", index=False)
    (out / "lineage.json").write_text(json.dumps(lineage, default=str, ensure_ascii=False, indent=2), encoding="utf-8")
    forecast_log.append(out / "forecast_log.csv", forecast, cards, mode, now)

    lineage.update({
        "posts_total": int(len(posts)), "posts_placed": int(len(placed)), "posts_pending": int(len(pending)),
        "news_total": int(len(news)), "bars_total": int(len(hourly)), "model_rows": int(len(panel)),
        "oos_predictions": int(len(preds)),
    })
    return RunResult(mode, now, since, posts, pending, news, hourly, panel, preds, metrics, extra,
                     forecast, coefs, cards, lineage)
