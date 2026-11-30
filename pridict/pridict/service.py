"""Orchestration shared by the API and the CLI."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import get_history
from .features import indicator_snapshot
from .model import Predictor
from .risk import risk_metrics

_predictor: Predictor | None = None


def predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        _predictor = Predictor()
    return _predictor


def _clean(values) -> list:
    return [None if (v is None or (isinstance(v, float) and np.isnan(v))) else round(float(v), 2)
            for v in values]


def stock_name(ticker: str) -> tuple[str, str | None]:
    if ticker in config.UNIVERSE:
        return config.UNIVERSE[ticker]
    return ticker, None


def _apply_as_of(df: pd.DataFrame, meta: dict, as_of: str | None) -> tuple[pd.DataFrame, dict, pd.Series | None]:
    """Backtest mode: cut the history at `as_of`. Returns (df_cut, meta, full_close_for_outcome)."""
    if not as_of:
        return df, meta, None
    try:
        cutoff = pd.Timestamp(as_of).normalize()
    except (ValueError, TypeError):
        raise ValueError(f"Invalid as_of date {as_of!r}; use YYYY-MM-DD")
    cut = df[df.index <= cutoff]
    if len(cut) < config.MIN_HISTORY_ROWS:
        raise ValueError(
            f"Not enough history before {as_of}: need {config.MIN_HISTORY_ROWS} bars, have {len(cut)}.")
    if cut.index[-1] == df.index[-1] and cutoff > df.index[-1]:
        raise ValueError(f"as_of {as_of} is after the last available bar ({df.index[-1].date()}).")
    meta = {**meta, "as_of": cut.index[-1].date().isoformat(), "rows": int(len(cut)),
            "backtest": True, "is_stale": False,
            "warning": f"Backtest mode: only data up to {cut.index[-1].date()} was used. "
                       "Any 'what actually happened' figure is for hindsight comparison."}
    return cut, meta, df["Close"]


def analyze_ticker(raw_ticker: str, as_of: str | None = None) -> dict:
    """Full analysis: data -> features -> prediction -> decision -> risk.

    With `as_of`, the model only sees data up to that date and the result includes
    what actually happened over the next HORIZON bars (if those bars exist).
    """
    df, meta = get_history(raw_ticker)
    df, meta, full_close = _apply_as_of(df, meta, as_of)
    close = df["Close"]
    ticker = meta["ticker"]
    name, sector = stock_name(ticker)
    p = predictor()

    prediction = p.predict(close)
    out = {
        "ticker": ticker,
        "name": name,
        "sector": sector,
        "in_training_universe": ticker in config.UNIVERSE,
        "data": meta,
        "prediction": prediction,
        "risk": risk_metrics(close),
        "indicators": indicator_snapshot(close),
        "model_skill": p.verdict,
        "disclaimer": config.DISCLAIMER,
        "realized": None,
    }
    if full_close is not None:
        h = prediction["horizon_days"]
        pos = full_close.index.get_loc(close.index[-1])
        if pos + h < len(full_close):
            r = float(full_close.iloc[pos + h] / full_close.iloc[pos] - 1)
            out["realized"] = {
                "horizon_end": full_close.index[pos + h].date().isoformat(),
                "return_pct": round(r * 100, 3),
                "went_up": r > 0,
                "price": round(float(full_close.iloc[pos + h]), 2),
                "predicted_direction_correct": (prediction["prob_up"] >= 0.5) == (r > 0),
            }
    return out


def history_payload(raw_ticker: str, days: int = 250, as_of: str | None = None) -> dict:
    df, meta = get_history(raw_ticker)
    df, meta, _ = _apply_as_of(df, meta, as_of)
    close = df["Close"]
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    std20 = close.rolling(20).std()
    tail = slice(-max(30, min(days, len(close))), None)
    return {
        "ticker": meta["ticker"],
        "data": meta,
        "dates": [d.date().isoformat() for d in close.index[tail]],
        "close": _clean(close.iloc[tail]),
        "sma20": _clean(sma20.iloc[tail]),
        "sma50": _clean(sma50.iloc[tail]),
        "bb_upper": _clean((sma20 + 2 * std20).iloc[tail]),
        "bb_lower": _clean((sma20 - 2 * std20).iloc[tail]),
    }


def universe_payload() -> list[dict]:
    return [{"ticker": t, "name": n, "sector": s} for t, (n, s) in config.UNIVERSE.items()]
