"""`python main.py doctor` - a two-minute check of every external piece.

Runs each Apify actor with a tiny input, one Exa query and one Yahoo
download, then prints what came back. Use it before the full run: it
costs a few cents and tells you immediately if a key is wrong, a channel
name is dead, or an actor changed its output fields.
"""
from __future__ import annotations

import os

import pandas as pd

from .config import secret

OK, FAIL = "  ok  ", " FAIL "


def run(settings) -> int:
    problems = 0
    now = pd.Timestamp.now(tz="UTC")
    since = now - pd.Timedelta(days=3)

    print("\nKeys")
    for k in ["APIFY_TOKEN", "EXA_API_KEY"]:
        print(f"[{OK if os.getenv(k) else FAIL}] {k}")
        problems += not os.getenv(k)

    print("\nPrices (Yahoo Finance)")
    try:
        import yfinance as yf
        h = yf.Ticker("005930.KS").history(period="5d", interval="60m")
        print(f"[{OK if len(h) else FAIL}] 005930.KS hourly bars: {len(h)}")
        problems += not len(h)
    except Exception as exc:
        print(f"[{FAIL}] yfinance: {exc}")
        problems += 1

    if secret("APIFY_TOKEN"):
        from .apify import ApifyClient
        from .sources import REGISTRY
        client = ApifyClient(secret("APIFY_TOKEN"), settings.data_dir / "raw_doctor")
        small = {**settings.raw}
        small["apify"] = {k: {**v} for k, v in settings.raw["apify"].items()}
        small["apify"]["naver"]["max_posts_per_stock"] = 10
        small["apify"]["lihkg"].update(max_threads_per_keyword=5, max_threads_for_replies=2, max_replies_per_thread=20)
        small["apify"]["telegram"]["max_messages_per_channel"] = 20

        class Tiny:                     # same interface as Settings, smaller limits
            raw = small
            def __getitem__(self, k): return small[k]

        print("\nApify actors")
        for ex in settings.exchanges.values():
            for src in ex.sources:
                one = type(ex)(**{**ex.__dict__, "tickers": ex.tickers[:1]}) if src != "telegram" else ex
                try:
                    df = REGISTRY[src].fetch(client, Tiny(), one, since)
                    print(f"[{OK if len(df) else FAIL}] {ex.code}/{src}: {len(df)} posts"
                          + (f"  e.g. {df['created_at'].iloc[0]:%Y-%m-%d %H:%M}Z  {df['text'].iloc[0][:60]!r}" if len(df) else
                             "  (0 rows: check channel names / actor input in config.yaml)"))
                    problems += not len(df)
                except Exception as exc:
                    print(f"[{FAIL}] {ex.code}/{src}: {exc}")
                    problems += 1

    if secret("EXA_API_KEY"):
        print("\nExa news")
        import requests
        r = requests.post("https://api.exa.ai/search", headers={"x-api-key": secret("EXA_API_KEY")},
                          json={"query": "Samsung Electronics stock news", "category": "news", "numResults": 3,
                                "startPublishedDate": since.strftime("%Y-%m-%dT%H:%M:%S.000Z")}, timeout=60)
        n = len(r.json().get("results", [])) if r.ok else 0
        print(f"[{OK if n else FAIL}] status {r.status_code}, {n} results")
        problems += not n

    print(f"\n{'All good - run `python main.py run`.' if not problems else f'{problems} problem(s) above.'}\n")
    return 1 if problems else 0
