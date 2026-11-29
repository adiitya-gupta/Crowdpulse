"""Support and resistance from ~6 months of daily bars.

Two independent methods, so the report can show where they agree:

1. Swing levels - local highs/lows (a bar higher/lower than the 3 bars on
   each side), clustered when they sit within ~half an ATR of each other.
   A level touched several times is stronger than a one-off spike.
2. Classic floor-trader pivots from the last completed session
   (P, S1/S2, R1/R2) - what many intraday traders actually watch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def atr(daily: pd.DataFrame, n: int = 14) -> float:
    h, l, c = daily["high"], daily["low"], daily["close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return float(tr.rolling(n).mean().iloc[-1])


def pivots(daily: pd.DataFrame) -> dict:
    last = daily.iloc[-1]
    p = (last["high"] + last["low"] + last["close"]) / 3
    rng = last["high"] - last["low"]
    return {"P": p, "R1": 2 * p - last["low"], "S1": 2 * p - last["high"], "R2": p + rng, "S2": p - rng}


def swing_levels(daily: pd.DataFrame, k: int = 3, tol: float | None = None) -> list[dict]:
    d = daily.reset_index(drop=True)
    pts = []
    for i in range(k, len(d) - k):
        win = d.iloc[i - k:i + k + 1]
        if d.at[i, "high"] == win["high"].max():
            pts.append((d.at[i, "high"], i))
        if d.at[i, "low"] == win["low"].min():
            pts.append((d.at[i, "low"], i))
    if not pts:
        return []
    tol = tol or 0.5 * atr(d)
    pts.sort()
    clusters, cur = [], [pts[0]]
    for price, i in pts[1:]:
        if price - np.mean([p for p, _ in cur]) <= tol:
            cur.append((price, i))
        else:
            clusters.append(cur)
            cur = [(price, i)]
    clusters.append(cur)
    n = len(d)
    out = []
    for cl in clusters:
        prices, idxs = [p for p, _ in cl], [i for _, i in cl]
        recency = 1 - (n - 1 - max(idxs)) / n          # 1.0 = touched recently
        out.append({"level": float(np.mean(prices)), "touches": len(cl),
                    "strength": round(len(cl) + recency, 2)})
    return out


def compute_levels(daily: pd.DataFrame, price: float) -> dict:
    daily = daily.dropna(subset=["high", "low", "close"])
    if len(daily) < 20:
        return {"support": [], "resistance": [], "pivots": {}, "atr": None}
    lv = swing_levels(daily)
    sup = sorted([x for x in lv if x["level"] < price * 0.998], key=lambda x: -x["level"])[:2]
    res = sorted([x for x in lv if x["level"] > price * 1.002], key=lambda x: x["level"])[:2]
    pv = pivots(daily)
    # Fall back to pivots when price is at a fresh high/low and no swing level exists on that side.
    if not sup:
        sup = [{"level": pv["S1"], "touches": 0, "strength": 0, "method": "pivot"}]
    if not res:
        res = [{"level": pv["R1"], "touches": 0, "strength": 0, "method": "pivot"}]
    return {"support": sup, "resistance": res, "pivots": pv, "atr": atr(daily)}
