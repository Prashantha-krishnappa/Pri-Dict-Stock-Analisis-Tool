#!/usr/bin/env python
"""Command-line prediction using the saved models (no training).

    python scripts/predict_cli.py TCS.NS
    python scripts/predict_cli.py reliance --json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pridict.data import DataUnavailable  # noqa: E402
from pridict.model import ModelNotFound  # noqa: E402
from pridict.service import analyze_ticker  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ticker")
    ap.add_argument("--json", action="store_true", help="print the full JSON result")
    args = ap.parse_args()
    try:
        r = analyze_ticker(args.ticker)
    except (DataUnavailable, ModelNotFound, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(r, indent=2))
        return 0

    p, k, d = r["prediction"], r["risk"], r["data"]
    print(f"{r['name']} ({r['ticker']})   data: {d['source']}, as of {d['as_of']}")
    if d["warning"]:
        print(f"  ! {d['warning']}")
    print(f"  Decision      : {p['action']} ({p['strength']})")
    print(f"  P(up {p['horizon_days']}d)     : {p['prob_up']:.1%}   confidence {p['confidence']:.1%}")
    print(f"  Expected move : {p['expected_return_pct']:+.2f}%  -> {p['predicted_price']}  "
          f"(typical error +/-{p['typical_error_pct']}%)")
    print(f"  Risk          : {k['level']}  (ann. vol {k['annualised_volatility_pct']}%, "
          f"1d VaR95 {k['var_1d_95_pct']}%)")
    print(f"  Regime        : {r['indicators']['regime']}   RSI {r['indicators']['rsi_14']}")
    print(f"  Model skill   : {r['model_skill']['text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
