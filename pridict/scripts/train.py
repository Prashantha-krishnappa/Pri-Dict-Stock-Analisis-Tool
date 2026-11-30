#!/usr/bin/env python
"""Train the Pri-Dict models and write models/*.joblib + meta.json + metrics.json.

    python scripts/train.py                 # uses the bundled snapshot (offline, ~1 min)
    python scripts/train.py --refresh       # download fresh history with yfinance first
    python scripts/train.py --fit-all       # ship a model fitted on ALL data (incl. test years)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pridict.training import train_and_save  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="download fresh data with yfinance (needs internet)")
    ap.add_argument("--fit-all", action="store_true", help="fit the shipped model on all data incl. the test period")
    args = ap.parse_args()
    train_and_save(refresh=args.refresh, fit_all=args.fit_all)
