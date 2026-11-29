"""CrowdPulse command line.

    python main.py run      live pipeline (needs APIFY_TOKEN, EXA_API_KEY in .env)
    python main.py demo     same pipeline on synthetic data, no keys needed
    python main.py check    score earlier forecasts against the bars that have since printed
    python main.py doctor   test every key and scraper with tiny inputs before a full run
"""
from __future__ import annotations

import argparse
import logging
import sys

from crowdpulse import forecast_log
from crowdpulse.config import load_settings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Retail-sentiment n+1 price forecaster for HKEX and KRX")
    ap.add_argument("command", choices=["run", "demo", "check", "doctor"])
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("urllib3", "yfinance", "peewee"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    settings = load_settings(args.config)

    if args.command == "doctor":
        from crowdpulse import doctor
        return doctor.run(settings)

    if args.command == "check":
        df = forecast_log.check(settings.output_dir / "forecast_log.csv", settings)
        s = forecast_log.summary(df)
        if not s:
            print("No live forecast has a printed outcome yet. Try again after the next bar closes.")
            return 0
        print(f"\nScored forecasts: {s['n']}")
        print(f"  model mean abs error : {s['mape_pct']:.3f}%")
        print(f"  naive mean abs error : {s['naive_mape_pct']:.3f}%   (next price = last price)")
        print(f"  direction hit rate   : {s['direction_hit']:.0%}")
        print("Details: output/forecast_log.csv (the next report run shows them too)")
        return 0

    from crowdpulse.pipeline import run
    from crowdpulse.report import build_report

    result = run(settings, mode="demo" if args.command == "demo" else "live")
    path = build_report(settings, result)
    m = result.metrics.set_index("model")
    print(f"\nReport written to {path}")
    print(m[["mae_bps", "hit_rate", "ic_spearman", "oos_r2_vs_naive", "total_pnl_pct"]].round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
