"""Per-ticker summary card: the numbers the brief asks for, plus the
extra reads (mention velocity, holder-verified mood, crowd-vs-news gap,
divergence and euphoria flags, the posts driving the mood)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .levels import compute_levels


def _wmean(df: pd.DataFrame) -> float:
    w = df["weight"].sum()
    return float((df["weight"] * df["sentiment"]).sum() / w) if w else 0.0


def _direction(score: float, bull: float, bear: float) -> str:
    return "Bullish" if score > bull else "Bearish" if score < bear else "Neutral"


def position_call(pred_ret: float, recent_sent: float, hurdle: float) -> tuple[str, str]:
    """LONG / SHORT / FLAT from the forecast; confidence from size and from
    whether the crowd agrees with the model."""
    if pred_ret > hurdle:
        side = "LONG"
    elif pred_ret < -hurdle:
        side = "SHORT"
    else:
        return "FLAT", "Forecast inside the cost hurdle"
    agrees = np.sign(pred_ret) == np.sign(recent_sent) and abs(recent_sent) > 0.05
    big = abs(pred_ret) > 2 * hurdle
    conf = "High" if (agrees and big) else "Medium" if (agrees or big) else "Low"
    why = ("model and crowd agree" if agrees else "model and crowd disagree") + (
        ", forecast > 2x hurdle" if big else "")
    return side, f"{conf} - {why}"


def build_cards(settings, posts, pending, news, bars, daily, forecast, now_utc) -> pd.DataFrame:
    s_cfg, m_cfg = settings["sentiment"], settings["model"]
    bull, bear = s_cfg["bull_threshold"], s_cfg["bear_threshold"]
    hurdle = m_cfg["position_hurdle_bps"] / 1e4
    now = pd.Timestamp(now_utc)
    cards = []
    for t in settings.tickers:
        ex = settings.exchanges[t.exchange]
        p = posts[posts["ticker"] == t.symbol]
        b = bars[bars["ticker"] == t.symbol].sort_values("bar_end")
        d = daily[daily["ticker"] == t.symbol].sort_values("date")
        n_ = news[news["ticker"] == t.symbol] if len(news) else news
        fc = forecast[forecast["ticker"] == t.symbol]
        if b.empty:
            continue
        price = float(b["close"].iloc[-1])
        last_close_at = b["bar_end"].iloc[-1]
        # Windows end at the last close, not at "now": run on a Saturday and a
        # 48h window would otherwise cover nothing but the weekend.
        anchor = pd.Timestamp(last_close_at)
        upto = p[p["created_at"] < anchor]

        # session-level price moves, in the exchange's own calendar
        local_day = b["bar_end"].dt.tz_convert(ex.timezone).dt.date
        sess_close = b.groupby(local_day)["close"].last()
        chg_1d = float(sess_close.iloc[-1] / sess_close.iloc[-2] - 1) if len(sess_close) > 1 else np.nan
        chg_3d = float(sess_close.iloc[-1] / sess_close.iloc[-4] - 1) if len(sess_close) > 3 else np.nan

        overall = _wmean(p) if len(p) else 0.0
        recent_p = upto[upto["created_at"] >= anchor - pd.Timedelta(hours=48)]
        prior_p = upto[upto["created_at"] < anchor - pd.Timedelta(hours=48)]
        recent = _wmean(recent_p) if len(recent_p) else overall
        momentum = recent - (_wmean(prior_p) if len(prior_p) else overall)
        bull_w = p.loc[p["sent_label"] == "bullish", "weight"].sum()
        bear_w = p.loc[p["sent_label"] == "bearish", "weight"].sum()
        bull_share = float(bull_w / (bull_w + bear_w)) if (bull_w + bear_w) else np.nan

        days = max(1.0, (anchor - upto["created_at"].min()).total_seconds() / 86400) if len(upto) else 1.0
        last24 = int((upto["created_at"] >= anchor - pd.Timedelta(hours=24)).sum())
        velocity = last24 / (len(upto) / days) if len(upto) else np.nan

        hv = p[p["holder_verified"] == True]  # noqa: E712  (column holds True/False/None)
        nh = p[p["holder_verified"] == False]  # noqa: E712
        news_sent = float(n_["sentiment"].mean()) if len(n_) else np.nan

        lv = compute_levels(d, price) if len(d) else {"support": [], "resistance": [], "pivots": {}, "atr": None}

        pred_ret = float(fc["pred_ret"].iloc[0]) if len(fc) else np.nan
        side, conf = position_call(pred_ret, recent, hurdle) if len(fc) else ("FLAT", "No forecast")

        flags = []
        if not np.isnan(chg_3d) and abs(momentum) > 0.08 and abs(chg_3d) > 0.01 and np.sign(momentum) != np.sign(chg_3d):
            flags.append(("Divergence", f"price {chg_3d:+.1%} over 3 sessions while crowd mood moved {momentum:+.2f}"))
        if recent > 0.35 and velocity > 1.8:
            flags.append(("Euphoria watch", "very bullish and unusually loud - historically a crowded-trade warning"))
        if recent < -0.35 and velocity > 1.8:
            flags.append(("Capitulation watch", "very bearish and unusually loud - selling pressure may be exhausting"))
        if not np.isnan(news_sent) and abs(recent - news_sent) > 0.3:
            flags.append(("Crowd vs news", f"retail {recent:+.2f} vs headlines {news_sent:+.2f}"))
        if len(p) < 30:
            flags.append(("Thin chatter", f"only {len(p)} posts in the window - read the mood with care"))

        top = (p.assign(impact=p["weight"] * p["sentiment"].abs())
                .sort_values("impact", ascending=False).head(3))
        top_posts = [{"source": r.source, "sentiment": float(r.sentiment), "label": r.sent_label,
                      "text": (f"{r.title} · {r.text}" if r.title else r.text)[:220],
                      "url": r.url, "at": r.created_at, "weight": float(r.weight)} for r in top.itertuples()]
        pend = pending[pending["ticker"] == t.symbol] if len(pending) else pending

        cards.append({
            "ticker": t.symbol, "name": t.name, "local_name": t.local_name, "exchange": t.exchange,
            "currency": ex.currency, "price": price, "last_close_at": last_close_at,
            "chg_1d": chg_1d, "chg_3d": chg_3d,
            "mentions": int(len(p)), "mentions_24h": last24, "velocity": velocity,
            "by_source": p["source"].value_counts().to_dict(),
            "sentiment": overall, "sentiment_48h": recent, "momentum": momentum,
            "direction": _direction(recent, bull, bear),
            "trend": "rising" if momentum > 0.05 else "falling" if momentum < -0.05 else "steady",
            "bull_share": bull_share,
            "holder_sent": _wmean(hv) if len(hv) >= 10 else np.nan, "holder_n": int(len(hv)),
            "nonholder_sent": _wmean(nh) if len(nh) >= 10 else np.nan,
            "news_n": int(len(n_)), "news_sent": news_sent,
            "news_items": n_.sort_values("published_at", ascending=False).head(3)[
                ["title", "url", "published_at", "sentiment"]].to_dict("records") if len(n_) else [],
            "pred_ret": pred_ret,
            "pred_close": float(fc["pred_close"].iloc[0]) if len(fc) else np.nan,
            "band_low": float(fc["band_low"].iloc[0]) if len(fc) else np.nan,
            "band_high": float(fc["band_high"].iloc[0]) if len(fc) else np.nan,
            "position": side, "confidence": conf,
            "support": lv["support"], "resistance": lv["resistance"], "pivots": lv["pivots"], "atr": lv["atr"],
            "flags": flags, "top_posts": top_posts,
            "pending_n": int(len(pend)), "pending_sent": _wmean(pend) if len(pend) else np.nan,
        })
    return pd.DataFrame(cards)
