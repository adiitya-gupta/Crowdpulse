"""Puts every post and news article on the price-bar clock.

The rule (the one place lookahead bias usually sneaks in):

    A post written at time t is assigned to the first bar whose close
    happens strictly AFTER t.

So features for bar k only ever contain posts written before bar k
closed, and the model predicts bar k+1 from them. A post written at
20:00 KST Monday lands in Tuesday's 09:00 bar, never in Monday's 15:00
bar, because Monday's close (15:30) had already happened.

Posts written after the last available bar closed can't be placed yet;
they are returned separately and shown in the report as "since the last
close".
"""
from __future__ import annotations

import pandas as pd


def assign_to_bars(items: pd.DataFrame, bars: pd.DataFrame, time_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if items.empty:
        return items.assign(bar_end=pd.Series(dtype="datetime64[ns, UTC]")), items
    left = items.sort_values(time_col).copy()
    left[time_col] = pd.to_datetime(left[time_col], utc=True).dt.as_unit("ns")
    right = bars[["ticker", "bar_end"]].sort_values("bar_end").copy()
    right["bar_end"] = pd.to_datetime(right["bar_end"], utc=True).dt.as_unit("ns")
    out = pd.merge_asof(
        left, right, left_on=time_col, right_on="bar_end", by="ticker",
        direction="forward", allow_exact_matches=False,
    )
    placed = out[out["bar_end"].notna()].copy()
    pending = out[out["bar_end"].isna()].drop(columns="bar_end")
    return placed, pending


def aggregate_posts(placed: pd.DataFrame) -> pd.DataFrame:
    """Per (ticker, bar_end): counts and engagement-weighted sentiment sums.

    Sums, not means, so later rolling windows can be combined exactly
    (mean over 6 bars = sum of weighted scores / sum of weights).
    """
    if placed.empty:
        return pd.DataFrame(columns=["ticker", "bar_end"])
    p = placed.assign(
        ws=placed["weight"] * placed["sentiment"],
        bull_w=placed["weight"] * (placed["sent_label"] == "bullish"),
        bear_w=placed["weight"] * (placed["sent_label"] == "bearish"),
    )
    g = p.groupby(["ticker", "bar_end"])
    agg = g.agg(n_posts=("post_id", "size"), w_sum=("weight", "sum"), ws_sum=("ws", "sum"),
                bull_w=("bull_w", "sum"), bear_w=("bear_w", "sum"))
    by_src = p.pivot_table(index=["ticker", "bar_end"], columns="source",
                           values=["ws", "weight", "post_id"],
                           aggfunc={"ws": "sum", "weight": "sum", "post_id": "count"}, fill_value=0)
    short = {"ws": "ws", "weight": "w", "post_id": "n"}
    by_src.columns = [f"{src}_{short[m]}" for m, src in by_src.columns]
    return agg.join(by_src).reset_index()


def aggregate_news(placed: pd.DataFrame) -> pd.DataFrame:
    if placed.empty:
        return pd.DataFrame(columns=["ticker", "bar_end", "news_n", "news_s_sum"])
    return (placed.groupby(["ticker", "bar_end"])
            .agg(news_n=("title", "size"), news_s_sum=("sentiment", "sum"))
            .reset_index())
