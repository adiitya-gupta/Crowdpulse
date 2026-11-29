"""Price bars from Yahoo Finance (yfinance) plus the session logic that
turns a bar's *start* time into the moment its close is actually known.

That moment - bar_end - is the clock everything else aligns to.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

import pandas as pd

log = logging.getLogger(__name__)


def bar_end(start_local: pd.Timestamp, exchange, interval: timedelta) -> pd.Timestamp:
    """When does the bar that starts at `start_local` close?

    Normally start + interval, but a bar never runs past the lunch break
    (HK 12:00) or the closing bell (HK 16:00, KR 15:30). Yahoo's 11:30 HK
    bar therefore ends at 12:00, and the 15:00 KR bar at 15:30.
    """
    end = start_local + interval
    day = start_local.normalize()
    caps = [b0 for b0, _ in exchange.breaks] + [exchange.close]
    for cap in caps:
        cap_ts = day + timedelta(hours=cap.hour, minutes=cap.minute)
        if start_local < cap_ts < end:
            end = cap_ts
    return end


def to_bars(raw: pd.DataFrame, exchange, symbol: str, interval: timedelta) -> pd.DataFrame:
    """yfinance frame -> tidy bars with UTC bar_start / bar_end."""
    if raw.empty:
        return pd.DataFrame()
    df = raw.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].copy()
    idx = df.index
    idx = idx.tz_localize(exchange.timezone) if idx.tz is None else idx.tz_convert(exchange.timezone)
    df.index = idx
    open_t, close_t = exchange.open, exchange.close
    t = df.index.time
    # Drop the zero-length auction prints Yahoo sometimes emits at the bell.
    df = df[(t >= open_t) & (t < close_t)]
    df = df[df["close"].notna() & (df["close"] > 0)]
    ends = [bar_end(s, exchange, interval) for s in df.index]
    out = pd.DataFrame({
        "exchange": exchange.code, "ticker": symbol,
        "bar_start": df.index.tz_convert("UTC"),
        "bar_end": pd.DatetimeIndex(ends).tz_convert("UTC"),
        "open": df["open"].values, "high": df["high"].values, "low": df["low"].values,
        "close": df["close"].values, "volume": df["volume"].values,
    })
    return out.reset_index(drop=True)


def fetch_prices(settings, now_utc: datetime) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (hourly ticker bars, hourly index bars, daily ticker bars)."""
    import yfinance as yf

    interval = timedelta(minutes=int(settings["bar_interval"].rstrip("m")))
    hist_start = (pd.Timestamp(now_utc) - pd.Timedelta(days=settings["price_history_days"])).date()
    lvl_start = (pd.Timestamp(now_utc) - pd.Timedelta(days=settings["level_history_days"])).date()
    hourly, index_bars, daily = [], [], []
    for ex in settings.exchanges.values():
        for sym in [t.symbol for t in ex.tickers] + [ex.index]:
            raw = yf.Ticker(sym).history(start=hist_start, interval=settings["bar_interval"], auto_adjust=False)
            bars = to_bars(raw, ex, sym, interval)
            if bars.empty:
                log.warning("no hourly bars for %s", sym)
                continue
            (index_bars if sym == ex.index else hourly).append(bars)
            if sym != ex.index:
                d = yf.Ticker(sym).history(start=lvl_start, interval="1d", auto_adjust=False)
                d = d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
                d = d.assign(ticker=sym, exchange=ex.code).reset_index(names="date")
                d["date"] = pd.to_datetime(d["date"]).dt.tz_localize(None)
                daily.append(d)
            log.info("prices %-10s %4d hourly bars", sym, len(bars))
    cat = lambda xs: pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()
    return cat(hourly), cat(index_bars), cat(daily)
