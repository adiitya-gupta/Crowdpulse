"""Walk-forward evaluation and the n+1 forecast.

Validation design
-----------------
* Expanding window, stepped one bar at a time. At each decision time t
  the model is refit on every row whose *target* was already known at t
  (next_bar_end <= t), then predicts the rows that close at t. Rows whose
  outcome straddles t are purged, which is the subtle leak a plain
  "train on earlier rows" split still has.
* The headline model (ridge on price + sentiment) is fixed in advance,
  not picked after looking at the test results. The other models are
  there as benchmarks:
    naive          - next price = current price (the bar to beat)
    ridge_price    - same model without sentiment features (ablation:
                     does sentiment add anything over price alone?)
    sentiment_only - one-feature model on 6-bar crowd sentiment
    gbm_full       - small gradient-boosted trees on all features
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import ALL_FEATURES, CORE_FEATURES, CORE_PRICE, SENTIMENT_FEATURES

log = logging.getLogger(__name__)
HEADLINE = "ridge_full"


def _ridge(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def model_specs(cfg) -> dict:
    a = cfg["ridge_alpha"]
    return {
        "ridge_full": (CORE_FEATURES, lambda: _ridge(a), 1),
        "ridge_price": (CORE_PRICE, lambda: _ridge(a), 1),
        "sentiment_only": (["sent_6"], lambda: _ridge(a), 1),
        "gbm_full": (ALL_FEATURES, lambda: HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=20,
            l2_regularization=1.0, random_state=7), cfg["gbm_refit_every"]),
    }


def _clip_target(y: pd.Series) -> pd.Series:
    # Winsorise training targets at 5 sigma: one halt-and-gap bar shouldn't steer the fit.
    s = y.std()
    return y.clip(-5 * s, 5 * s) if s and np.isfinite(s) else y


def walk_forward(panel: pd.DataFrame, cfg) -> pd.DataFrame:
    data = panel.dropna(subset=["target"]).reset_index(drop=True)
    times = np.sort(data["bar_end"].unique())
    start = int(len(times) * cfg["min_train_fraction"])
    specs = model_specs(cfg)
    fitted = {name: None for name in specs}
    last_fit = {name: -10**9 for name in specs}
    out = []
    for step, t in enumerate(times[start:]):
        train = data[data["next_bar_end"] <= t]
        test = data[data["bar_end"] == t]
        if len(train) < 40 or test.empty:
            continue
        row = test[["ticker", "exchange", "bar_end", "next_bar_end", "close", "next_close", "target"]].copy()
        row["naive"] = 0.0
        for name, (feats, factory, every) in specs.items():
            if fitted[name] is None or step - last_fit[name] >= every:
                m = factory()
                m.fit(train[feats].values, _clip_target(train["target"]).values)
                fitted[name], last_fit[name] = m, step
            row[name] = fitted[name].predict(test[feats].values)
        out.append(row)
    if not out:
        raise RuntimeError("Not enough bars for walk-forward evaluation - check the price/social windows.")
    preds = pd.concat(out, ignore_index=True)
    log.info("walk-forward: %d out-of-sample predictions over %d decision times", len(preds), preds["bar_end"].nunique())
    return preds


def _strategy(df: pd.DataFrame, col: str, hurdle: float, cost: float) -> pd.DataFrame:
    """Long/short/flat each bar on the sign of the forecast; pay `cost` per unit position change."""
    res = []
    for _, g in df.sort_values("bar_end").groupby("ticker"):
        pos = np.where(g[col] > hurdle, 1.0, np.where(g[col] < -hurdle, -1.0, 0.0))
        turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
        pnl = pos * (np.exp(g["target"].values) - 1) - turn * cost
        res.append(pd.DataFrame({"bar_end": g["bar_end"].values, "ticker": g["ticker"].values,
                                 "pos": pos, "pnl": pnl}))
    return pd.concat(res, ignore_index=True)


def evaluate(preds: pd.DataFrame, cfg) -> tuple[pd.DataFrame, dict]:
    hurdle = cfg["position_hurdle_bps"] / 1e4
    cost = cfg["cost_bps"] / 1e4
    y = preds["target"]
    sse_naive = float((y ** 2).sum())
    rows, curves = [], {}
    for name in ["naive"] + list(model_specs(cfg)):
        p = preds[name]
        err = y - p
        nz = (y != 0) & (p != 0)
        hits = int((np.sign(y[nz]) == np.sign(p[nz])).sum())
        n = int(nz.sum())
        hit = hits / n if n else np.nan
        p_hit = stats.binomtest(hits, n, 0.5, alternative="greater").pvalue if n else np.nan
        ic = stats.spearmanr(p, y).statistic if p.std() > 0 else np.nan
        d = err ** 2 - y ** 2                              # loss differential vs naive
        dm_p = (2 * (1 - stats.norm.cdf(abs(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))))) if d.std() > 0 else np.nan)
        price_err = (preds["close"] * np.exp(p) - preds["next_close"]).abs() / preds["next_close"]
        strat = _strategy(preds, name, hurdle, cost) if name != "naive" else None
        traded = strat[strat["pos"] != 0] if strat is not None else None
        rows.append({
            "model": name,
            "mae_bps": float(err.abs().mean() * 1e4),
            "rmse_bps": float(np.sqrt((err ** 2).mean()) * 1e4),
            "price_mape_pct": float(price_err.mean() * 100),
            "oos_r2_vs_naive": float(1 - (err ** 2).sum() / sse_naive) if sse_naive else np.nan,
            "hit_rate": hit, "hit_n": n, "hit_p_value": p_hit,
            "ic_spearman": ic, "dm_p_value": dm_p,
            "trades": int(len(traded)) if traded is not None else 0,
            "avg_trade_bps": float(traded["pnl"].mean() * 1e4) if traded is not None and len(traded) else np.nan,
            # average per stock, so it matches the equal-weighted curve in the report
            "total_pnl_pct": float(strat["pnl"].sum() / strat["ticker"].nunique() * 100) if strat is not None else 0.0,
        })
        if strat is not None:
            curves[name] = strat.groupby("bar_end")["pnl"].sum().cumsum() / strat["ticker"].nunique() * 100
    table = pd.DataFrame(rows)

    by_ex = []
    for ex, g in preds.groupby("exchange"):
        e = g["target"] - g[HEADLINE]
        nz = (g["target"] != 0) & (g[HEADLINE] != 0)
        by_ex.append({"exchange": ex, "n": len(g),
                      "mae_bps": float(e.abs().mean() * 1e4),
                      "naive_mae_bps": float(g["target"].abs().mean() * 1e4),
                      "hit_rate": float((np.sign(g.loc[nz, "target"]) == np.sign(g.loc[nz, HEADLINE])).mean())})
    return table, {"curves": curves, "by_exchange": pd.DataFrame(by_ex)}


def final_forecast(panel: pd.DataFrame, preds: pd.DataFrame, cfg) -> tuple[pd.DataFrame, pd.Series]:
    """Fit the headline model on everything with a known outcome; forecast each ticker's next bar."""
    known = panel.dropna(subset=["target"])
    latest = panel.sort_values("bar_end").groupby("ticker").tail(1)
    model = _ridge(cfg["ridge_alpha"])
    model.fit(known[CORE_FEATURES].values, _clip_target(known["target"]).values)
    pred = model.predict(latest[CORE_FEATURES].values)

    resid = preds["target"] - preds[HEADLINE]
    q10, q90 = resid.quantile(0.10), resid.quantile(0.90)
    resid_sd = resid.std()

    fc = latest[["ticker", "exchange", "bar_end", "close"]].copy()
    fc["pred_ret"] = pred
    fc["pred_close"] = fc["close"] * np.exp(pred)
    fc["band_low"] = fc["close"] * np.exp(pred + q10)
    fc["band_high"] = fc["close"] * np.exp(pred + q90)
    fc["signal_to_noise"] = pred / resid_sd if resid_sd else np.nan
    coefs = pd.Series(model[-1].coef_, index=CORE_FEATURES).sort_values(key=np.abs, ascending=False)
    return fc.reset_index(drop=True), coefs


def placebo_test(panel: pd.DataFrame, cfg, real_ic: float, n_runs: int = 30, seed: int = 3) -> dict:
    """Is the sentiment edge real, or would random chatter score as well?

    Each run shuffles the sentiment features in time *within each ticker*
    (price features stay intact), re-runs the full walk-forward for the
    headline model, and records the IC. If real sentiment is no better
    than shuffled sentiment, the p-value will be large.
    """
    rng = np.random.default_rng(seed)
    feats, factory, _ = model_specs(cfg)[HEADLINE]
    data = panel.dropna(subset=["target"]).reset_index(drop=True)
    times = np.sort(data["bar_end"].unique())
    start = int(len(times) * cfg["min_train_fraction"])
    ics = []
    for _ in range(n_runs):
        shuf = data.copy()
        for _, idx in shuf.groupby("ticker").groups.items():
            perm = rng.permutation(len(idx))
            shuf.loc[idx, SENTIMENT_FEATURES] = shuf.loc[idx, SENTIMENT_FEATURES].values[perm]
        p_all, y_all = [], []
        for t in times[start:]:
            train = shuf[shuf["next_bar_end"] <= t]
            test = shuf[shuf["bar_end"] == t]
            if len(train) < 40 or test.empty:
                continue
            m = factory().fit(train[feats].values, _clip_target(train["target"]).values)
            p_all.extend(m.predict(test[feats].values))
            y_all.extend(test["target"].values)
        ics.append(stats.spearmanr(p_all, y_all).statistic)
    ics = np.array(ics)
    return {"runs": n_runs, "real_ic": float(real_ic), "placebo_ic_mean": float(ics.mean()),
            "placebo_ic_p95": float(np.quantile(ics, 0.95)),
            "p_value": float((np.sum(ics >= real_ic) + 1) / (n_runs + 1)), "placebo_ics": ics.tolist()}
