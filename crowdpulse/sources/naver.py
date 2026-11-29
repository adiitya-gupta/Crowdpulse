"""Naver Finance stock discussion boards (종목토론실) via Apify.

Each KRX stock has its own board, so no keyword matching is needed:
the stock code *is* the ticker. Naver also tells us whether the author
is a verified holder of the stock (isHolderVerified), which I use as a
"skin in the game" signal in the report.
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd

from ..text import POST_COLUMNS, finalize

KST = "Asia/Seoul"


def fetch(client, settings, exchange, since_utc: datetime) -> pd.DataFrame:
    cfg = settings["apify"]["naver"]
    code_to_symbol = {t.naver_code: t.symbol for t in exchange.tickers if t.naver_code}
    run_input = {
        "stocks": list(code_to_symbol),
        "dateFrom": pd.Timestamp(since_utc).tz_convert(KST).strftime("%Y-%m-%d"),
        "maxResults": cfg["max_posts_per_stock"],
    }
    items = client.run_actor(cfg["actor"], run_input)
    return normalize(items, code_to_symbol, exchange.code)


def normalize(items: list[dict], code_to_symbol: dict, exchange_code: str) -> pd.DataFrame:
    rows = []
    for it in items:
        if it.get("type") != "post":
            continue
        if it.get("postType") not in (None, "normal"):
            continue          # automatic price-move alerts are not opinions
        if it.get("isCleanbotPassed") is False:
            continue          # Naver's own abuse filter flagged it
        symbol = code_to_symbol.get(str(it.get("stockCode")))
        if not symbol:
            continue
        rows.append({
            "source": "naver", "exchange": exchange_code, "ticker": symbol,
            "post_id": f"naver:{it.get('postId')}",
            "created_at": pd.Timestamp(it["writtenAt"]).tz_convert("UTC"),  # KST -> UTC
            "title": it.get("title"), "text": it.get("text"),
            "author": it.get("author"),
            "likes": it.get("likes"), "dislikes": it.get("dislikes"), "views": it.get("views"),
            "reposts": None, "replies": None, "author_followers": None,
            "holder_verified": bool(it.get("isHolderVerified")),
            "url": it.get("url"),
        })
    return finalize(pd.DataFrame(rows, columns=POST_COLUMNS))
