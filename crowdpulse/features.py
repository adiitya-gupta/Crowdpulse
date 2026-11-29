"""Builds the model table: one row per (ticker, hourly bar).

Every feature on row k uses only information available when bar k
closed. The target is the log return of bar k+1. tests/test_no_lookahead.py
checks this by corrupting all future data and confirming that no
feature on earlier rows changes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRICE_FEATURES = ["ret_1", "ret_3", "ret_6", "vol_6", "volume_z", "range_pos", "mkt_ret_1", "overnight_next"]
SENTIMENT_FEATURES = ["sent_6", "sent_18", "sent_mom", "bullbear_6", "mention_z",
                      "forum_sent_6", "channel_sent_6", "news_sent", "crowd_news_gap"]
ALL_FEATURES = PRICE_FEATURES + SENTIMENT_FEATURES

# The headline linear model uses a small, fixed subset. With ~200 training
# rows, nine features and strong shrinkage generalise better than all
# seventeen; the gradient-boosted benchmark still sees everything.
CORE_PRICE = ["ret_1", "ret_3", "vol_6", "mkt_ret_1", "overnight_next"]
CORE_SENTIMENT = ["sent_6", "sent_mom", "mention_z", "news_sent"]
CORE_FEATURES = CORE_PRICE + CORE_SENTIMENT

FORUM_SOURCES = {"naver", "lihkg"}       # per-stock discussion boards
CHANNEL_SOURCES = {"telegram"}           # broadcast channels


def _ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0, np.nan)).fillna(0.0)


def _one_ticker(g: pd.DataFrame, exchange) -> pd.DataFrame:
    g = g.sort_values("bar_end").copy()
    c = np.log(g["close"])
    g["ret_1"] = c.diff()
    g["ret_3"] = c.diff(3)
    g["ret_6"] = c.diff(6)
    g["vol_6"] = g["ret_1"].rolling(6).std()
    lv = np.log1p(g["volume"].astype(float))
    g["volume_z"] = ((lv - lv.rolling(30, min_periods=10).mean()) / lv.rolling(30, min_periods=10).std()).fillna(0)
    hi, lo = g["high"].rolling(6).max(), g["low"].rolling(6).min()
    g["range_pos"] = _ratio(g["close"] - lo, hi - lo)
    # Known from the exchange calendar, not from data: does bar k+1 start a new session?
    local_end = g["bar_end"].dt.tz_convert(exchange.timezone)
    g["overnight_next"] = ((local_end.dt.hour == exchange.close.hour)
                           & (local_end.dt.minute == exchange.close.minute)).astype(float)

    for col in ["n_posts", "w_sum", "ws_sum", "bull_w", "bear_w", "news_n", "news_s_sum"]:
        g[col] = g[col].fillna(0.0) if col in g else 0.0
    roll = lambda s, n: s.rolling(n, min_periods=1).sum()
    g["sent_6"] = _ratio(roll(g["ws_sum"], 6), roll(g["w_sum"], 6))
    g["sent_18"] = _ratio(roll(g["ws_sum"], 18), roll(g["w_sum"], 18))
    g["sent_mom"] = g["sent_6"] - g["sent_18"]
    bull, bear = roll(g["bull_w"], 6), roll(g["bear_w"], 6)
    g["bullbear_6"] = _ratio(bull - bear, bull + bear)
    m = np.log1p(roll(g["n_posts"], 6))
    # Baseline uses only *earlier* bars (shift(1)), so a spike is judged against the past.
    g["mention_z"] = ((m - m.expanding(min_periods=6).mean().shift(1))
                      / m.expanding(min_periods=6).std().shift(1)).replace([np.inf, -np.inf], np.nan).fillna(0)

    for name, srcs in [("forum", FORUM_SOURCES), ("channel", CHANNEL_SOURCES)]:
        ws = sum((g[f"{s}_ws"] for s in srcs if f"{s}_ws" in g), pd.Series(0.0, index=g.index)).fillna(0)
        w = sum((g[f"{s}_w"] for s in srcs if f"{s}_w" in g), pd.Series(0.0, index=g.index)).fillna(0)
        g[f"{name}_sent_6"] = _ratio(roll(ws, 6), roll(w, 6))

    # News decays with a half-life of ~2 sessions instead of a hard window.
    g["news_sent"] = _ratio(g["news_s_sum"].ewm(halflife=12).mean(), g["news_n"].ewm(halflife=12).mean())
    g["crowd_news_gap"] = g["sent_18"] - g["news_sent"]

    g["next_close"] = g["close"].shift(-1)
    g["next_bar_end"] = g["bar_end"].shift(-1)
    g["target"] = np.log(g["next_close"] / g["close"])
    return g


def _ns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["bar_end"] = pd.to_datetime(df["bar_end"], utc=True).dt.as_unit("ns")
    return df


def build_panel(bars, index_bars, post_agg, news_agg, settings, since_utc) -> pd.DataFrame:
    df = _ns(bars)
    for agg in (post_agg, news_agg):
        if agg is not None and len(agg):
            df = df.merge(_ns(agg), on=["ticker", "bar_end"], how="left")

    if index_bars is not None and len(index_bars):
        ib = _ns(index_bars).sort_values("bar_end")
        ib["mkt_ret_1"] = ib.groupby("ticker")["close"].transform(lambda s: np.log(s).diff())
        idx_map = {ex.index: code for code, ex in settings.exchanges.items()}
        ib["exchange"] = ib["ticker"].map(idx_map)
        df = df.merge(ib[["exchange", "bar_end", "mkt_ret_1"]], on=["exchange", "bar_end"], how="left")
    if "mkt_ret_1" not in df:
        df["mkt_ret_1"] = 0.0
    df["mkt_ret_1"] = df["mkt_ret_1"].fillna(0.0)

    parts = [_one_ticker(g, settings.exchanges[g["exchange"].iloc[0]]) for _, g in df.groupby("ticker")]
    panel = pd.concat(parts, ignore_index=True)
    # Only keep rows whose sentiment window lies inside the scraped period;
    # earlier bars would show "zero chatter" simply because we didn't scrape it.
    panel = panel[panel["bar_end"] >= pd.Timestamp(since_utc) + pd.Timedelta(hours=24)]
    panel = panel.dropna(subset=PRICE_FEATURES)
    return panel.sort_values(["bar_end", "ticker"]).reset_index(drop=True)
