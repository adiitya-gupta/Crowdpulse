"""LIHKG (連登) via Apify, in two passes.

Pass 1 searches LIHKG site-wide for each ticker's keywords and returns
threads. Pass 2 pulls the replies of the busiest threads, because on
LIHKG the real conversation happens in the replies, and every reply has
its own timestamp, which is what lets it line up with hourly price bars.
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd

from ..text import POST_COLUMNS, TickerMatcher, clean, finalize


def _search_terms(ticker) -> list[str]:
    # LIHKG posters write names, not codes: search the Chinese names plus the
    # English name. Korean aliases, cashtags and numeric codes only burn credit here.
    chinese = [k for k in ticker.keywords if any("一" <= ch <= "鿿" for ch in k)]
    return chinese + [ticker.name.split()[0]]


def fetch(client, settings, exchange, since_utc: datetime) -> pd.DataFrame:
    cfg = settings["apify"]["lihkg"]
    proxy = cfg.get("proxy", {"useApifyProxy": True})
    days = max(1, (pd.Timestamp.now(tz="UTC") - pd.Timestamp(since_utc)).days)
    term_to_symbol = {}
    for t in exchange.tickers:
        for k in _search_terms(t):
            term_to_symbol.setdefault(k, t.symbol)

    threads = client.run_actor(cfg["actor"], {
        "mode": "search",
        "keywords": list(term_to_symbol),
        "order": "desc_create_time",
        "maxItems": cfg["max_threads_per_keyword"],
        "dateFrom": f"{days}d",
        "proxyConfiguration": proxy,
    })

    replies = []
    if cfg.get("fetch_replies"):
        busy = sorted(threads, key=lambda r: r.get("reply_count") or 0, reverse=True)
        ids = list(dict.fromkeys(str(r["thread_id"]) for r in busy if r.get("thread_id")))
        ids = ids[: cfg["max_threads_for_replies"]]
        if ids:
            replies = client.run_actor(cfg["actor"], {
                "mode": "thread", "threadIds": ids,
                "maxItems": len(ids), "maxReplies": cfg["max_replies_per_thread"],
                "proxyConfiguration": proxy,
            })
    return normalize(threads, replies, exchange, term_to_symbol, since_utc)


def normalize(threads, replies, exchange, term_to_symbol, since_utc) -> pd.DataFrame:
    matcher = TickerMatcher(exchange.tickers)
    thread_ticker: dict[str, list[str]] = {}
    rows = []

    for th in threads:
        if "reply_id" in th:
            continue
        body = th.get("own_text") or th.get("content") or ""
        hits = [t.symbol for t in matcher.match(f"{th.get('title', '')} {body}")]
        if not hits and th.get("source_query") in term_to_symbol:
            hits = [term_to_symbol[th["source_query"]]]
        if not hits:
            continue
        tid = str(th.get("thread_id"))
        thread_ticker[tid] = hits
        for sym in hits:
            rows.append(_row(f"lihkg:t{tid}", sym, exchange.code, th.get("created_at"), th.get("title"),
                             body, th.get("author"), th.get("like_count"), th.get("dislike_count"),
                             th.get("reply_count"), th.get("thread_url")))

    for rp in replies:
        if "reply_id" not in rp:
            continue
        tid = str(rp.get("thread_id"))
        text = clean(rp.get("own_text") or rp.get("content"))
        # A reply belongs to its thread's ticker unless it explicitly names another one.
        named = [t.symbol for t in matcher.match(text)]
        for sym in named or thread_ticker.get(tid, []):
            rows.append(_row(f"lihkg:r{rp.get('reply_id')}", sym, exchange.code, rp.get("created_at"), "",
                             text, rp.get("author"), rp.get("like_count"), rp.get("dislike_count"),
                             None, f"https://lihkg.com/thread/{tid}/page/1"))

    df = finalize(pd.DataFrame(rows, columns=POST_COLUMNS))
    return df[df["created_at"] >= pd.Timestamp(since_utc)].reset_index(drop=True)


def _row(pid, sym, ex, ts, title, text, author, likes, dislikes, replies, url):
    return {
        "source": "lihkg", "exchange": ex, "ticker": sym, "post_id": pid,
        "created_at": ts, "title": title, "text": text, "author": author,
        "likes": likes, "dislikes": dislikes, "views": None, "reposts": None,
        "replies": replies, "author_followers": None, "holder_verified": None, "url": url,
    }