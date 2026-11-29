"""Public Telegram channels via Apify.

Channels are not organised per stock, so one message can mention two
tickers ("Samsung and Hynix both up on HBM") and then counts for both.
The channel's subscriber count is the author-follower field.
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd

from ..text import POST_COLUMNS, TickerMatcher, finalize


def fetch(client, settings, exchange, since_utc: datetime) -> pd.DataFrame:
    cfg = settings["apify"]["telegram"]
    if not exchange.telegram_channels:
        return finalize(pd.DataFrame(columns=POST_COLUMNS))
    keywords = sorted({k for t in exchange.tickers for k in t.keywords})
    items = client.run_actor(cfg["actor"], {
        "channels": exchange.telegram_channels,
        "maxMessages": cfg["max_messages_per_channel"],
        "oldestMessageDate": pd.Timestamp(since_utc).strftime("%Y-%m-%d"),
        "keywords": keywords,           # server-side pre-filter, saves credit
        "includeChannelInfo": True,
        "includeComments": False,
    })
    return normalize(items, exchange, since_utc)


def normalize(items: list[dict], exchange, since_utc) -> pd.DataFrame:
    matcher = TickerMatcher(exchange.tickers)
    subscribers = {
        (it.get("channelUsername") or "").lower(): it.get("subscribers")
        for it in items if it.get("rowType") == "profile"
    }
    rows = []
    for it in items:
        if it.get("rowType") != "message" or not it.get("text"):
            continue
        channel = (it.get("channelUsername") or "").lower()
        for t in matcher.match(it["text"]):
            rows.append({
                "source": "telegram", "exchange": exchange.code, "ticker": t.symbol,
                "post_id": f"tg:{channel}:{it.get('messageId')}",
                "created_at": it.get("date"), "title": "", "text": it["text"],
                "author": channel, "likes": it.get("totalReactions"), "dislikes": None,
                "views": it.get("views"), "reposts": None, "replies": it.get("commentCount"),
                "author_followers": subscribers.get(channel), "holder_verified": None,
                "url": it.get("url"),
            })
    df = finalize(pd.DataFrame(rows, columns=POST_COLUMNS))
    return df[df["created_at"] >= pd.Timestamp(since_utc)].reset_index(drop=True)
