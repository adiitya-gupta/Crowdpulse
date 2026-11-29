"""Shared post schema, ticker matching, cleaning and engagement weighting."""
from __future__ import annotations

import math
import re
import unicodedata

import numpy as np
import pandas as pd

from .config import Ticker

# Every source is normalised into exactly these columns.
POST_COLUMNS = [
    "source", "exchange", "ticker", "post_id", "created_at", "title", "text",
    "author", "likes", "dislikes", "views", "reposts", "replies",
    "author_followers", "holder_verified", "url",
]

URL_RE = re.compile(r"https?://\S+")
WS_RE = re.compile(r"\s+")


def empty_posts() -> pd.DataFrame:
    return pd.DataFrame(columns=POST_COLUMNS)


def clean(text: str | None) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = URL_RE.sub(" ", text)
    return WS_RE.sub(" ", text).strip()


class TickerMatcher:
    """Maps free text to the tickers it talks about.

    ASCII keywords get word boundaries ("BYD" must not match "BYDE"),
    CJK keywords are plain substrings because those scripts have no spaces.
    Exclusions are removed *before* matching, so "카카오뱅크" never counts
    as a Kakao mention while "카카오뱅크 말고 카카오" still does.
    """

    def __init__(self, tickers: list[Ticker]):
        self.rules = []
        for t in tickers:
            pats = []
            for kw in t.keywords:
                esc = re.escape(kw)
                if kw.isascii():
                    pats.append(rf"(?<![A-Za-z0-9]){esc}(?![A-Za-z0-9])")
                else:
                    pats.append(esc)
            inc = re.compile("|".join(pats), re.IGNORECASE)
            exc = re.compile("|".join(re.escape(e) for e in t.exclude), re.IGNORECASE) if t.exclude else None
            self.rules.append((t, inc, exc))

    def match(self, text: str) -> list[Ticker]:
        hits = []
        for t, inc, exc in self.rules:
            s = exc.sub(" ", text) if exc else text
            if inc.search(s):
                hits.append(t)
        return hits


def dedupe(posts: pd.DataFrame) -> pd.DataFrame:
    """Drop copy-paste spam: identical text from the same source+ticker
    within the window is kept once (the earliest copy)."""
    if posts.empty:
        return posts
    key = posts["text"].str.lower().str.replace(r"[^\w]", "", regex=True).str[:200]
    posts = posts.assign(_k=key).sort_values("created_at")
    short = posts["_k"].str.len() < 4      # emoji-only posts are not duplicates of each other
    keep = short | ~posts.duplicated(subset=["source", "ticker", "_k"], keep="first")
    return posts[keep].drop(columns="_k")


def engagement_weight(df: pd.DataFrame) -> pd.Series:
    """How much one post should count in an aggregate.

    Log-scaled so a viral post matters more without drowning everything
    else: 1 like ≈ +0.7, 100 likes ≈ +4.6. Reposts count double (they
    re-broadcast the opinion), views and follower counts count a quarter
    (cheap signals, and missing on some sources). Capped at 8.
    """
    f = lambda c: pd.to_numeric(df[c], errors="coerce").fillna(0).clip(lower=0)
    w = (1
         + np.log1p(f("likes") + f("dislikes") + 2 * f("reposts") + f("replies"))
         + 0.25 * np.log1p(f("views"))
         + 0.25 * np.log1p(f("author_followers")))
    return w.clip(upper=8.0)


def finalize(posts: pd.DataFrame) -> pd.DataFrame:
    """Type-coerce, drop empties, add engagement weight. Used by every source."""
    if posts.empty:
        return empty_posts().assign(weight=pd.Series(dtype=float))
    posts = posts.copy()
    posts["created_at"] = pd.to_datetime(posts["created_at"], utc=True, errors="coerce")
    posts["title"] = posts["title"].fillna("").map(clean)
    posts["text"] = posts["text"].fillna("").map(clean)
    for c in ["likes", "dislikes", "views", "reposts", "replies", "author_followers"]:
        posts[c] = pd.to_numeric(posts[c], errors="coerce")
    posts = posts.dropna(subset=["created_at"])
    posts = posts[(posts["text"].str.len() + posts["title"].str.len()) > 0]
    posts = dedupe(posts)
    posts["weight"] = engagement_weight(posts)
    return posts.reset_index(drop=True)


def safe_int(x) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan
