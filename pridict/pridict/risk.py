"""Basic risk indication.

Reused from the notebook: Monte Carlo VaR / CVaR (normal returns, 10,000 paths,
21-day horizon, 95%). Added: historical 1-day VaR/CVaR, annualised volatility,
1-year max drawdown and a LOW / MEDIUM / HIGH label.

The label thresholds are simple heuristics for large-cap equities, not a
calibrated risk model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252
MC_SIMS = 10_000
MC_HORIZON = 21
CONF = 0.95
LOW_VOL, HIGH_VOL = 22.0, 32.0   # annualised volatility in %


def risk_metrics(close: pd.Series, lookback: int = TRADING_DAYS, seed: int = 42) -> dict:
    close = close.dropna().astype(float)
    rets = close.pct_change().dropna().tail(lookback)
    if len(rets) < 60:
        raise ValueError("Need at least ~60 daily returns for risk metrics")

    mu, sigma = float(rets.mean()), float(rets.std())
    ann_vol = sigma * np.sqrt(TRADING_DAYS) * 100

    # historical 1-day VaR / CVaR
    q = np.percentile(rets, (1 - CONF) * 100)
    hist_var = float(q)
    hist_cvar = float(rets[rets <= q].mean())

    # Monte Carlo 21-day VaR / CVaR (seeded -> reproducible)
    rng = np.random.default_rng(seed)
    sims = rng.normal(mu, sigma, (MC_SIMS, MC_HORIZON))
    cum = np.prod(1 + sims, axis=1) - 1
    mc_var = float(np.percentile(cum, (1 - CONF) * 100))
    mc_cvar = float(cum[cum <= mc_var].mean())

    window = close.tail(lookback)
    drawdown = window / window.cummax() - 1
    max_dd = float(drawdown.min())

    if ann_vol < LOW_VOL:
        level = "LOW"
    elif ann_vol < HIGH_VOL:
        level = "MEDIUM"
    else:
        level = "HIGH"

    return {
        "level": level,
        "annualised_volatility_pct": round(ann_vol, 2),
        "var_1d_95_pct": round(hist_var * 100, 2),
        "cvar_1d_95_pct": round(hist_cvar * 100, 2),
        "mc_var_21d_95_pct": round(mc_var * 100, 2),
        "mc_cvar_21d_95_pct": round(mc_cvar * 100, 2),
        "max_drawdown_1y_pct": round(max_dd * 100, 2),
        "lookback_days": int(len(rets)),
        "method": "historical 1-day + Monte Carlo 21-day (normal returns); level from annualised volatility",
    }
