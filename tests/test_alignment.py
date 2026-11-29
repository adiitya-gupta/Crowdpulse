from datetime import timedelta

import pandas as pd
import pytest

from crowdpulse.align import assign_to_bars
from crowdpulse.config import load_settings
from crowdpulse.prices import bar_end

S = load_settings()
HK, KR = S.exchanges["HK"], S.exchanges["KR"]
H1 = timedelta(hours=1)


def ts(s, tz):
    return pd.Timestamp(s).tz_localize(tz)


@pytest.mark.parametrize("start,expected", [
    ("2026-11-24 09:30", "2026-11-24 10:30"),
    ("2026-11-24 11:30", "2026-11-24 12:00"),   # stops at the lunch break
    ("2026-11-24 15:00", "2026-11-24 16:00"),
])
def test_hk_bar_end(start, expected):
    assert bar_end(ts(start, HK.timezone), HK, H1) == ts(expected, HK.timezone)


def test_kr_last_bar_ends_at_the_bell():
    assert bar_end(ts("2026-11-24 15:00", KR.timezone), KR, H1) == ts("2026-11-24 15:30", KR.timezone)


def _bars():
    tz = KR.timezone
    ends = [ts("2026-11-24 14:00", tz), ts("2026-11-24 15:00", tz), ts("2026-11-24 15:30", tz),
            ts("2026-11-25 10:00", tz), ts("2026-11-25 11:00", tz)]
    return pd.DataFrame({"ticker": "005930.KS", "bar_end": pd.DatetimeIndex(ends).tz_convert("UTC")})


def _post(local):
    return pd.DataFrame({"ticker": ["005930.KS"], "created_at": [ts(local, KR.timezone).tz_convert("UTC")]})


def test_post_inside_session_goes_to_bar_that_closes_after_it():
    placed, _ = assign_to_bars(_post("2026-11-24 14:20"), _bars(), "created_at")
    assert placed["bar_end"].iloc[0] == ts("2026-11-24 15:00", KR.timezone)


def test_post_exactly_at_a_close_belongs_to_the_next_bar():
    # the 15:00 close price was already printed when this post appeared, so it can't inform that bar
    placed, _ = assign_to_bars(_post("2026-11-24 15:00"), _bars(), "created_at")
    assert placed["bar_end"].iloc[0] == ts("2026-11-24 15:30", KR.timezone)


def test_evening_post_lands_in_next_mornings_first_bar():
    placed, _ = assign_to_bars(_post("2026-11-24 20:00"), _bars(), "created_at")
    assert placed["bar_end"].iloc[0] == ts("2026-11-25 10:00", KR.timezone)


def test_post_after_last_close_is_pending_not_forced_into_a_bar():
    placed, pending = assign_to_bars(_post("2026-11-25 12:30"), _bars(), "created_at")
    assert placed.empty and len(pending) == 1


def test_to_bars_handles_a_yfinance_style_frame():
    from crowdpulse.prices import to_bars
    idx = pd.DatetimeIndex(["2026-11-24 09:30", "2026-11-24 10:30", "2026-11-24 11:30", "2026-11-24 13:00",
                            "2026-11-24 14:00", "2026-11-24 15:00", "2026-11-24 16:00"]).tz_localize(HK.timezone)
    raw = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": [500, 501, 502, 503, 504, 505, 505],
                        "Volume": 100, "Dividends": 0.0, "Stock Splits": 0.0}, index=idx)
    bars = to_bars(raw, HK, "0700.HK", H1)
    assert len(bars) == 6                              # the 16:00 auction print is dropped
    ends = bars["bar_end"].dt.tz_convert(HK.timezone).dt.strftime("%H:%M").tolist()
    assert ends == ["10:30", "11:30", "12:00", "14:00", "15:00", "16:00"]
