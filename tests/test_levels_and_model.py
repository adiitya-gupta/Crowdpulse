import numpy as np
import pandas as pd

from crowdpulse.levels import compute_levels
from crowdpulse.model import _strategy


def test_repeated_floor_is_found_as_support():
    rng = np.random.default_rng(1)
    # price oscillates between ~100 and ~110 for months, now sits at 106
    t = np.arange(120)
    close = 105 + 5 * np.sin(t / 4) + rng.normal(0, 0.3, len(t))
    close[-1] = 106
    daily = pd.DataFrame({"high": close + 0.5, "low": close - 0.5, "close": close})
    lv = compute_levels(daily, 106.0)
    assert 98.5 < lv["support"][0]["level"] < 101.5
    assert lv["support"][0]["touches"] >= 3
    assert 108.5 < lv["resistance"][0]["level"] < 111.5


def test_strategy_charges_costs_on_position_changes():
    df = pd.DataFrame({
        "bar_end": pd.date_range("2026-11-20", periods=4, freq="h", tz="UTC"), "ticker": "X",
        "m": [0.01, 0.01, -0.01, 0.0], "target": [0.0, 0.0, 0.0, 0.0],
    })
    res = _strategy(df, "m", hurdle=0.001, cost=0.001)
    # long, hold, flip to short (2 units of turnover), flat (1 unit)
    assert np.allclose(res["pnl"].values, [-0.001, 0.0, -0.002, -0.001])
