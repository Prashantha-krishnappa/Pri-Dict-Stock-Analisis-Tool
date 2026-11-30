"""Historical price retrieval.

Order of preference for a ticker:
  1. fresh cache  (data/cache, younger than CACHE_TTL_HOURS)
  2. live download via yfinance (then cached)
  3. stale cache from an earlier live download
  4. bundled snapshot (data/snapshot, Close prices 2018-2024, 15 NSE stocks)

The source actually used is always returned in the metadata so the API/UI can
say so. Nothing is ever silently substituted.
"""
from __future__ import annotations

import re
import time
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from . import config

_TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-&^]{0,19}$")


class DataUnavailable(Exception):
    """No usable price history could be found for the ticker."""


def candidates(raw: str) -> list[str]:
    """'tcs' -> ['TCS.NS', 'TCS'];  'AAPL' -> ['AAPL.NS', 'AAPL'];  'TCS.NS' -> ['TCS.NS']."""
    t = (raw or "").strip().upper().replace(" ", "")
    if not _TICKER_RE.match(t):
        raise ValueError(f"Invalid ticker symbol: {raw!r}")
    if "." in t or t.startswith("^"):
        return [t]
    return [t + ".NS", t]


def _safe_name(ticker: str) -> str:
    return re.sub(r"[^A-Z0-9.\-_]", "_", ticker)


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten columns, drop tz, keep sorted unique dates with a positive Close."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df.index = df.index.normalize()
    df.index.name = "Date"
    if "Close" not in df.columns:
        raise DataUnavailable("Downloaded data has no Close column")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[df["Close"].notna() & (df["Close"] > 0)]
    keep = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
    return df[keep].astype(float)


def load_snapshot(ticker: str) -> pd.DataFrame | None:
    p = config.SNAPSHOT_DIR / f"{_safe_name(ticker)}.csv"
    if not p.exists():
        return None
    return _normalise(pd.read_csv(p, parse_dates=["Date"], index_col="Date"))


def _cache_path(ticker: str) -> Path:
    return config.CACHE_DIR / f"{_safe_name(ticker)}.csv"


def _load_cache(ticker: str) -> tuple[pd.DataFrame, float] | None:
    p = _cache_path(ticker)
    if not p.exists():
        return None
    try:
        df = _normalise(pd.read_csv(p, parse_dates=["Date"], index_col="Date"))
    except Exception:
        return None
    return df, p.stat().st_mtime


def _save_cache(ticker: str, df: pd.DataFrame) -> None:
    try:
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(_cache_path(ticker), index_label="Date")
    except OSError:
        pass  # caching is best-effort


def fetch_live(ticker: str, period: str | None = None) -> pd.DataFrame | None:
    """Download daily history with yfinance. Returns None on any failure."""
    if config.OFFLINE:
        return None
    try:
        import yfinance as yf  # optional dependency
    except ImportError:
        return None
    try:
        raw = yf.Ticker(ticker).history(
            period=period or config.LIVE_HISTORY_PERIOD,
            interval="1d",
            auto_adjust=True,
            timeout=15,
        )
        if raw is None or raw.empty:
            return None
        return _normalise(raw)
    except Exception:
        return None


def _meta(ticker: str, df: pd.DataFrame, source: str, note: str | None) -> dict:
    as_of = df.index[-1].date()
    age = (date.today() - as_of).days
    stale = age > config.STALE_AFTER_DAYS
    warning = None
    if source == "snapshot":
        warning = (
            f"Using the bundled offline snapshot (last bar {as_of}, {age} days old). "
            "The signal refers to the 5 trading days after that date, not to today. "
            "Install yfinance and run with internet access for current data."
        )
    elif stale:
        warning = f"Latest available bar is {age} days old ({as_of})."
    if note:
        warning = f"{warning} {note}".strip() if warning else note
    return {
        "ticker": ticker,
        "source": source,
        "as_of": as_of.isoformat(),
        "age_days": age,
        "is_stale": stale,
        "rows": int(len(df)),
        "warning": warning,
    }


def get_history(raw_ticker: str) -> tuple[pd.DataFrame, dict]:
    """Return (price DataFrame with Close, metadata) or raise DataUnavailable.

    Order for each candidate symbol:
      1. fresh cache        -> source "cache"
      2. live download      -> source "live"      (and the cache is refreshed)
      3. stale cache        -> source "cache", warning "Live refresh failed; ..."
      4. bundled snapshot   -> source "snapshot"

    Cache age is measured with epoch seconds (time.time() vs the file's mtime),
    so it does not depend on the machine's time zone.
    """
    tried = []
    for ticker in candidates(raw_ticker):
        tried.append(ticker)
        cached = _load_cache(ticker)
        cache_ok = cached is not None and len(cached[0]) >= config.MIN_HISTORY_ROWS

        # 1. fresh cache
        if cache_ok:
            cache_df, mtime = cached
            if (time.time() - mtime) < config.CACHE_TTL_HOURS * 3600:
                return cache_df, _meta(ticker, cache_df, "cache", None)

        # 2. live download
        live = fetch_live(ticker)
        if live is not None and len(live) >= config.MIN_HISTORY_ROWS:
            _save_cache(ticker, live)
            return live, _meta(ticker, live, "live", None)

        # 3. stale cache (the refresh above failed)
        if cache_ok:
            return cached[0], _meta(
                ticker, cached[0], "cache",
                "Live refresh failed; showing the last cached download.",
            )

        # 4. bundled snapshot
        snap = load_snapshot(ticker)
        if snap is not None and len(snap) >= config.MIN_HISTORY_ROWS:
            return snap, _meta(ticker, snap, "snapshot", None)

    raise DataUnavailable(
        f"No price history available for {raw_ticker!r} (tried {', '.join(tried)}). "
        "Check the symbol, install yfinance and make sure you are online; "
        "offline mode only knows the 15 bundled NSE stocks."
    )


def load_training_frames(refresh: bool = False) -> dict[str, pd.DataFrame]:
    """All universe tickers for training. refresh=True pulls fresh data via yfinance."""
    frames: dict[str, pd.DataFrame] = {}
    for ticker in config.UNIVERSE:
        df = None
        if refresh:
            df = fetch_live(ticker, period="max")
            if df is not None:
                # keep from the snapshot start so the data range is comparable
                df = df[df.index >= "2018-01-01"]
        if df is None:
            df = load_snapshot(ticker)
        if df is not None and len(df) >= config.MIN_HISTORY_ROWS:
            frames[ticker] = df
    return frames


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
