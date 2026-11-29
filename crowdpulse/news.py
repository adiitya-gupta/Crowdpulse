"""Recent news per ticker from Exa (https://exa.ai).

Two queries per ticker - one English, one in the local language - so we
see both the international wire coverage and what local retail reads.
Called through the REST endpoint; results are cached in data/raw/.
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

from .text import clean

log = logging.getLogger(__name__)
EXA_URL = "https://api.exa.ai/search"
LOCAL_SUFFIX = {"HK": "股價 新聞", "KR": "주가 뉴스"}


def _queries(ticker) -> list[str]:
    return [
        f"{ticker.name} ({ticker.symbol}) stock news",
        f"{ticker.local_name} {LOCAL_SUFFIX.get(ticker.exchange, 'stock')}",
    ]


def fetch_news(settings, api_key: str, since_utc: datetime, cache_dir: Path) -> tuple[pd.DataFrame, list[dict]]:
    cfg = settings["exa"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows, calls = [], []
    for t in settings.tickers:
        for q in _queries(t):
            body = {
                "query": q,
                "type": "auto",
                "category": "news",
                "numResults": cfg["results_per_query"],
                "startPublishedDate": pd.Timestamp(since_utc).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                "contents": {
                    "text": {"maxCharacters": cfg["max_text_chars"]},
                    "highlights": {"query": f"{t.name} shares outlook", "maxCharacters": 400},
                },
            }
            key = hashlib.sha1(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]
            cache = cache_dir / f"exa__{t.symbol}__{key}.json"
            if cache.exists():
                data = json.loads(cache.read_text(encoding="utf-8"))
            else:
                try:
                    r = requests.post(EXA_URL, json=body, headers={"x-api-key": api_key}, timeout=60)
                except requests.RequestException as exc:
                    log.warning("exa %s failed: %s", q, exc)
                    continue
                if r.status_code >= 400:
                    log.warning("exa %s failed (%s): %s", q, r.status_code, r.text[:200])
                    continue
                data = r.json()
                cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            calls.append({"ticker": t.symbol, "query": q, "results": len(data.get("results", [])),
                          "cost_usd": (data.get("costDollars") or {}).get("total")})
            for res in data.get("results", []):
                highlights = " ".join(res.get("highlights") or [])
                rows.append({
                    "exchange": t.exchange, "ticker": t.symbol, "query": q,
                    "title": clean(res.get("title")), "url": res.get("url"),
                    "published_at": res.get("publishedDate"),
                    "snippet": clean(highlights or (res.get("text") or "")[:600]),
                })
    return finalize_news(pd.DataFrame(rows)), calls


def finalize_news(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["exchange", "ticker", "query", "title", "url", "published_at", "snippet"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    df = df.copy()
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce")
    df = df.dropna(subset=["published_at"])
    # The same story often comes back from both queries; keep it once per ticker.
    df["_k"] = df["title"].str.lower().str.replace(r"\W", "", regex=True).str[:80]
    df = df.drop_duplicates(subset=["ticker", "url"]).drop_duplicates(subset=["ticker", "_k"])
    return df.drop(columns="_k").sort_values("published_at").reset_index(drop=True)
