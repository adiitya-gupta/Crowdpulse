"""Loads config.yaml and environment secrets into small typed objects."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import time
from pathlib import Path

import yaml

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # dotenv is optional
    pass

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Ticker:
    symbol: str
    name: str
    local_name: str
    exchange: str
    keywords: list[str]
    exclude: list[str] = field(default_factory=list)
    naver_code: str | None = None


@dataclass
class Exchange:
    code: str
    name: str
    timezone: str
    currency: str
    index: str
    open: time
    close: time
    breaks: list[tuple[time, time]]
    sources: list[str]
    telegram_channels: list[str]
    tickers: list[Ticker]


@dataclass
class Settings:
    raw: dict
    exchanges: dict[str, Exchange]
    data_dir: Path
    output_dir: Path

    @property
    def tickers(self) -> list[Ticker]:
        return [t for ex in self.exchanges.values() for t in ex.tickers]

    def ticker(self, symbol: str) -> Ticker:
        for t in self.tickers:
            if t.symbol == symbol:
                return t
        raise KeyError(symbol)

    def __getitem__(self, key):
        return self.raw[key]


def _t(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def load_settings(path: str | Path | None = None) -> Settings:
    path = Path(path or ROOT / "config.yaml")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    exchanges = {}
    for code, ex in raw["exchanges"].items():
        tickers = [
            Ticker(
                symbol=t["symbol"], name=t["name"], local_name=t.get("local_name", t["name"]),
                exchange=code, keywords=t["keywords"], exclude=t.get("exclude", []),
                naver_code=t.get("naver_code"),
            )
            for t in ex["tickers"]
        ]
        s = ex["session"]
        exchanges[code] = Exchange(
            code=code, name=ex["name"], timezone=ex["timezone"], currency=ex["currency"],
            index=ex["index"], open=_t(s["open"]), close=_t(s["close"]),
            breaks=[(_t(a), _t(b)) for a, b in s.get("breaks", [])],
            sources=ex["sources"], telegram_channels=ex.get("telegram_channels", []),
            tickers=tickers,
        )
    data_dir = ROOT / "data"
    output_dir = ROOT / "output"
    data_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)
    return Settings(raw=raw, exchanges=exchanges, data_dir=data_dir, output_dir=output_dir)


def secret(name: str, required: bool = False) -> str | None:
    val = os.getenv(name)
    if required and not val:
        raise RuntimeError(
            f"{name} is not set. Copy .env.example to .env and fill it in, "
            f"or run `python main.py demo` to try the pipeline without keys."
        )
    return val
