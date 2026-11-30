"""Feature engineering.

All features are computed from the Close series only and are scale-free
(returns, ratios, oscillators), so one pooled model can score any ticker, and
training and live inference use exactly the same code.

Every feature at time t uses data up to and including t (no look-ahead). This
is enforced by tests/test_pipeline.py::test_features_are_causal.

Reused from the original notebook: RSI, MACD, SMA/EMA, Bollinger Bands, ROC,
rolling volatility, lagged returns and the Bull/Bear/Sideways regime idea.
The notebook's regime function used full-sample quantiles (look-ahead); here
the quantiles are trailing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import HORIZON

FEATURE_COLUMNS = [
    # momentum / lagged returns
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "ret_21", "ret_63",
    # volatility
    "vol_5", "vol_10", "vol_21", "vol_63", "vol_ratio_5_21",
    # oscillators
    "rsi_14", "macd_norm", "macd_signal_norm", "macd_hist_norm",
    # trend (price vs moving averages)
    "px_sma_10", "px_sma_20", "px_sma_50", "px_sma_100",
    "sma20_sma50", "sma50_sma100", "ema12_ema26",
    # Bollinger
    "bb_pos", "bb_width",
    # range position
    "dist_high_126", "dist_low_126",
    # regime (causal)
    "regime",
]

REGIME_LABELS = {1: "Bull", 0: "Sideways", -1: "Bear"}


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's RSI."""
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn
    out = 100 - 100 / (1 + rs)
    out = out.where(dn != 0, 100.0)
    return out.where(up.notna())


def market_regime(close: pd.Series, window: int = 50) -> pd.Series:
    """Bull (1) / Sideways (0) / Bear (-1), using only past data.

    Bull: price >2% above its SMA and volatility below its trailing 70th pct.
    Bear: price >2% below its SMA and volatility above its trailing median.
    """
    sma = close.rolling(window).mean()
    pos = close / sma - 1
    vol = close.pct_change().rolling(window).std()
    q_hi = vol.rolling(252, min_periods=126).quantile(0.7)
    q_mid = vol.rolling(252, min_periods=126).quantile(0.5)
    regime = pd.Series(0.0, index=close.index)
    regime[(pos > 0.02) & (vol < q_hi)] = 1.0
    regime[(pos < -0.02) & (vol > q_mid)] = -1.0
    regime[q_hi.isna() | sma.isna()] = np.nan
    return regime


def compute_features(close: pd.Series) -> pd.DataFrame:
    """Return a DataFrame of FEATURE_COLUMNS indexed like `close`."""
    close = close.astype(float)
    ret = close.pct_change()
    f = pd.DataFrame(index=close.index)

    for n in (1, 2, 3, 5, 10, 21, 63):
        f[f"ret_{n}"] = close.pct_change(n)

    for n in (5, 10, 21, 63):
        f[f"vol_{n}"] = ret.rolling(n).std()
    f["vol_ratio_5_21"] = f["vol_5"] / f["vol_21"]

    f["rsi_14"] = rsi(close, 14)

    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    f["macd_norm"] = macd / close
    f["macd_signal_norm"] = macd_sig / close
    f["macd_hist_norm"] = (macd - macd_sig) / close
    f["ema12_ema26"] = ema12 / ema26 - 1

    sma = {n: close.rolling(n).mean() for n in (10, 20, 50, 100)}
    for n in (10, 20, 50, 100):
        f[f"px_sma_{n}"] = close / sma[n] - 1
    f["sma20_sma50"] = sma[20] / sma[50] - 1
    f["sma50_sma100"] = sma[50] / sma[100] - 1

    std20 = close.rolling(20).std()
    f["bb_pos"] = (close - sma[20]) / (2 * std20)
    f["bb_width"] = 4 * std20 / sma[20]

    f["dist_high_126"] = close / close.rolling(126).max() - 1
    f["dist_low_126"] = close / close.rolling(126).min() - 1

    f["regime"] = market_regime(close)
    return f[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)


def add_targets(close: pd.Series, feats: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Attach forward-looking targets (training only; never used at inference)."""
    out = feats.copy()
    out["fwd_ret"] = close.shift(-horizon) / close - 1
    out["label"] = (out["fwd_ret"] > 0).astype(float).where(out["fwd_ret"].notna())
    # date on which the label becomes known; used to purge train/test overlap
    idx = pd.Series(close.index, index=close.index)
    out["label_end"] = idx.shift(-horizon)
    return out


def latest_features(close: pd.Series) -> tuple[pd.Series, pd.Timestamp]:
    """Feature vector for the most recent bar. Raises if history is too short."""
    f = compute_features(close)
    last = f.iloc[-1]
    if last.isna().any():
        missing = list(last[last.isna()].index)
        raise ValueError(
            f"Not enough history to compute features (missing: {missing[:4]}...). "
            "Need roughly 1 year of daily data."
        )
    return last, f.index[-1]


def indicator_snapshot(close: pd.Series) -> dict:
    """Human-readable indicator values for the dashboard."""
    f = compute_features(close)
    last = f.iloc[-1]
    sma = {n: float(close.rolling(n).mean().iloc[-1]) for n in (20, 50, 100)}
    regime = last["regime"]
    code = None if pd.isna(regime) else int(regime)
    return {
        "rsi_14": _num(last["rsi_14"]),
        "macd_hist_pct": _num(last["macd_hist_norm"] * 100),
        "sma_20": _num(sma[20]),
        "sma_50": _num(sma[50]),
        "sma_100": _num(sma[100]),
        "bb_position": _num(last["bb_pos"]),
        "ret_5d_pct": _num(last["ret_5"] * 100),
        "ret_21d_pct": _num(last["ret_21"] * 100),
        "volatility_21d_pct": _num(last["vol_21"] * 100),
        "regime": REGIME_LABELS.get(code, "Unknown"),
        "regime_code": code,
    }


def _num(x, nd: int = 4):
    return None if x is None or pd.isna(x) else round(float(x), nd)
