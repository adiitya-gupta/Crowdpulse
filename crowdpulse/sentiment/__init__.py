"""Scores every post and news item. Adds: sentiment, sent_label, sent_hits,
and (if the LLM engine ran) sentiment_lexicon / sentiment_llm for comparison."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .lexicon import label, score_text

log = logging.getLogger(__name__)


def _score_frame(df: pd.DataFrame, text: pd.Series, settings, cache_dir) -> pd.DataFrame:
    cfg = settings["sentiment"]
    df = df.copy()
    lex = text.map(score_text)
    df["sentiment_lexicon"] = lex.map(lambda x: x[0]).astype(float)
    df["sent_hits"] = lex.map(lambda x: x[1]).astype(int)
    df["sentiment"] = df["sentiment_lexicon"]
    df["sentiment_engine"] = "lexicon"

    if cfg["engine"] == "llm" and len(df):
        from .llm import LLMScorer
        try:
            scorer = LLMScorer(cache_dir / "sentiment_llm.jsonl")
        except RuntimeError as exc:   # no key on this machine: keep the lexicon scores
            log.warning("%s - using the lexicon instead", exc)
            df["sent_label"] = df["sentiment"].map(lambda s: label(s, cfg["bull_threshold"], cfg["bear_threshold"]))
            return df
        llm = pd.Series(scorer.score(text.tolist()), index=df.index, dtype=float)
        df["sentiment_llm"] = llm
        has = llm.notna()
        df.loc[has, "sentiment"] = llm[has]
        df.loc[has, "sentiment_engine"] = "llm"

    df["sent_label"] = df["sentiment"].map(lambda s: label(s, cfg["bull_threshold"], cfg["bear_threshold"]))
    return df


def score_posts(posts: pd.DataFrame, settings, cache_dir) -> pd.DataFrame:
    text = (posts["title"].fillna("") + " " + posts["text"].fillna("")).str.strip()
    return _score_frame(posts, text, settings, cache_dir)


def score_news(news: pd.DataFrame, settings, cache_dir) -> pd.DataFrame:
    if news.empty:
        return news.assign(sentiment=pd.Series(dtype=float), sent_label=pd.Series(dtype=str))
    text = (news["title"].fillna("") + ". " + news["snippet"].fillna("")).str.strip()
    return _score_frame(news, text, settings, cache_dir)


def engine_agreement(df: pd.DataFrame) -> dict | None:
    """When both engines ran: how often do they agree on direction?"""
    if "sentiment_llm" not in df or df["sentiment_llm"].notna().sum() < 20:
        return None
    d = df.dropna(subset=["sentiment_llm"])
    a, b = np.sign(d["sentiment_lexicon"].round(2)), np.sign(d["sentiment_llm"].round(2))
    return {"n": int(len(d)), "direction_agreement": float((a == b).mean()),
            "correlation": float(d["sentiment_lexicon"].corr(d["sentiment_llm"]))}
