"""Keeps every live forecast and scores it once the real bar prints.

`python main.py run` appends its n+1 forecasts to output/forecast_log.csv.
`python main.py check` (run any time later) downloads the bars that have
since closed, fills in what actually happened, and prints the scorecard.
This is the truest out-of-sample test there is: the forecast was written
down before the outcome existed.
"""
from __future__ import annotations

import logging
from datetime import timedelta

import numpy as np
import pandas as pd

from .prices import to_bars

log = logging.getLogger(__name__)
COLS = ["run_at", "mode", "ticker", "base_bar_end", "base_close", "pred_ret", "pred_close", "position",
        "actual_bar_end", "actual_close", "actual_ret", "abs_err_pct", "naive_abs_err_pct", "direction_hit"]


def append(path, forecast: pd.DataFrame, cards: pd.DataFrame, mode: str, run_at) -> None:
    pos = cards.set_index("ticker")["position"] if len(cards) else pd.Series(dtype=str)
    new = pd.DataFrame({
        "run_at": pd.Timestamp(run_at).isoformat(), "mode": mode, "ticker": forecast["ticker"],
        "base_bar_end": forecast["bar_end"].map(lambda x: pd.Timestamp(x).isoformat()),
        "base_close": forecast["close"], "pred_ret": forecast["pred_ret"], "pred_close": forecast["pred_close"],
        "position": forecast["ticker"].map(pos),
    })
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLS)
    both = pd.concat([old, new], ignore_index=True)
    both = both.drop_duplicates(subset=["mode", "ticker", "base_bar_end"], keep="last")
    both.reindex(columns=COLS).to_csv(path, index=False)


def check(path, settings) -> pd.DataFrame:
    import yfinance as yf

    if not path.exists():
        raise FileNotFoundError("No forecasts yet - run `python main.py run` first.")
    log_df = pd.read_csv(path)
    open_rows = log_df[(log_df["mode"] == "live") & log_df["actual_close"].isna()]
    interval = timedelta(minutes=int(settings["bar_interval"].rstrip("m")))
    for sym, rows in open_rows.groupby("ticker"):
        t = settings.ticker(sym)
        ex = settings.exchanges[t.exchange]
        start = (pd.to_datetime(rows["base_bar_end"]).min() - pd.Timedelta(days=2)).date()
        bars = to_bars(yf.Ticker(sym).history(start=start, interval=settings["bar_interval"]), ex, sym, interval)
        for i, r in rows.iterrows():
            nxt = bars[bars["bar_end"] > pd.Timestamp(r["base_bar_end"])]
            if nxt.empty:
                continue
            a = nxt.iloc[0]
            log_df.loc[i, "actual_bar_end"] = a["bar_end"].isoformat()
            log_df.loc[i, "actual_close"] = a["close"]
            log_df.loc[i, "actual_ret"] = np.log(a["close"] / r["base_close"])
            log_df.loc[i, "abs_err_pct"] = abs(r["pred_close"] - a["close"]) / a["close"] * 100
            log_df.loc[i, "naive_abs_err_pct"] = abs(r["base_close"] - a["close"]) / a["close"] * 100
            log_df.loc[i, "direction_hit"] = float(np.sign(r["pred_ret"]) == np.sign(np.log(a["close"] / r["base_close"])))
    log_df.to_csv(path, index=False)
    return log_df


def summary(log_df: pd.DataFrame) -> dict | None:
    done = log_df[(log_df["mode"] == "live") & log_df["actual_close"].notna()]
    if done.empty:
        return None
    return {"n": int(len(done)),
            "mape_pct": float(done["abs_err_pct"].mean()),
            "naive_mape_pct": float(done["naive_abs_err_pct"].mean()),
            "direction_hit": float(done["direction_hit"].mean()),
            "rows": done}
