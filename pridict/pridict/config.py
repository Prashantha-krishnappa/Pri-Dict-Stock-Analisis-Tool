"""Central configuration for Pri-Dict."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SNAPSHOT_DIR = DATA_DIR / "snapshot"   # bundled historical Close prices (2018-2024)
CACHE_DIR = DATA_DIR / "cache"         # live downloads are cached here
MODELS_DIR = ROOT / "models"
FRONTEND_DIR = ROOT / "frontend"

# Prediction target: will the close be higher HORIZON trading days from now?
HORIZON = 5

# Decision thresholds on P(up). Probabilities come from class-balanced models,
# so 0.50 means "no edge relative to the training base rate".
BUY_THRESHOLD = 0.55
SELL_THRESHOLD = 0.45

# Live data
CACHE_TTL_HOURS = 6
LIVE_HISTORY_PERIOD = "5y"
MIN_HISTORY_ROWS = 220          # enough warm-up for the longest indicator window
STALE_AFTER_DAYS = 6            # snapshot/cache older than this is flagged stale

# Set PRIDICT_OFFLINE=1 to never attempt a network call (tests, air-gapped use).
OFFLINE = os.environ.get("PRIDICT_OFFLINE", "0") == "1"

# Universe the models were trained on (taken from the original notebook).
UNIVERSE: dict[str, tuple[str, str]] = {
    "TCS.NS": ("Tata Consultancy Services", "IT"),
    "INFY.NS": ("Infosys", "IT"),
    "WIPRO.NS": ("Wipro", "IT"),
    "HDFCBANK.NS": ("HDFC Bank", "Banking"),
    "ICICIBANK.NS": ("ICICI Bank", "Banking"),
    "KOTAKBANK.NS": ("Kotak Mahindra Bank", "Banking"),
    "RELIANCE.NS": ("Reliance Industries", "Energy"),
    "ONGC.NS": ("ONGC", "Energy"),
    "NTPC.NS": ("NTPC", "Energy"),
    "ITC.NS": ("ITC Limited", "FMCG"),
    "HINDUNILVR.NS": ("Hindustan Unilever", "FMCG"),
    "NESTLEIND.NS": ("Nestle India", "FMCG"),
    "SUNPHARMA.NS": ("Sun Pharmaceutical", "Pharma"),
    "DRREDDY.NS": ("Dr Reddy's Laboratories", "Pharma"),
    "DIVISLAB.NS": ("Divi's Laboratories", "Pharma"),
}

DISCLAIMER = (
    "Educational decision-support tool, not investment advice. Short-horizon "
    "stock direction is close to unpredictable; see the model's measured "
    "out-of-sample performance before relying on any signal."
)
