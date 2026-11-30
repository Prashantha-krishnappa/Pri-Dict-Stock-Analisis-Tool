"""Training + honest evaluation of the pooled Pri-Dict models.

Design (all chosen to avoid the problems found in the original notebook):
  * ONE pooled model over all stocks, scale-free Close-based features.
  * Chronological split by date, with a purge so no training label window
    overlaps the validation/test period:
        train: up to the end of year (Y-3)   val: year (Y-2)   test: years Y-1..Y
    (for data ending 2024: train <=2021, val 2022, test 2023-2024)
  * Scaler/statistics are fitted on training rows only (inside sklearn Pipelines).
  * Shipped models are fitted on train+val; the test period is never fitted on.
  * Reported against honest baselines (majority class, zero-return forecast).

Models:
  classifier : soft-voting of HistGradientBoosting (LightGBM-style), RandomForest
               and a regularised LogisticRegression -> P(up in HORIZON days)
  regressor  : average of HistGradientBoosting + RandomForest -> expected return
"""
from __future__ import annotations

import json
import platform
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .data import load_training_frames
from .features import FEATURE_COLUMNS, add_targets, compute_features

SEED = 42


# --------------------------------------------------------------------------- data
def build_panel(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    parts = []
    for ticker, df in frames.items():
        close = df["Close"]
        panel = add_targets(close, compute_features(close))
        panel["ticker"] = ticker
        panel["date"] = panel.index
        parts.append(panel)
    full = pd.concat(parts, ignore_index=True)
    return full.dropna(subset=FEATURE_COLUMNS + ["fwd_ret", "label", "label_end"]).reset_index(drop=True)


def split_dates(panel: pd.DataFrame) -> dict[str, pd.Timestamp]:
    end_year = int(panel["date"].max().year)
    return {
        "val_start": pd.Timestamp(f"{end_year - 2}-01-01"),
        "test_start": pd.Timestamp(f"{end_year - 1}-01-01"),
    }


def split_panel(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    s = split_dates(panel)
    # purge: a row is usable for training only if its label was known before the next period
    train = panel[(panel["date"] < s["val_start"]) & (panel["label_end"] < s["val_start"])]
    val = panel[(panel["date"] >= s["val_start"]) & (panel["date"] < s["test_start"])
                & (panel["label_end"] < s["test_start"])]
    test = panel[panel["date"] >= s["test_start"]]
    dev = panel[(panel["date"] < s["test_start"]) & (panel["label_end"] < s["test_start"])]  # train+val
    return {"train": train, "val": val, "test": test, "dev": dev}


# --------------------------------------------------------------------------- models
def make_classifier():
    return VotingClassifier(
        estimators=[
            ("hgb", HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.04, max_iter=150, min_samples_leaf=200,
                l2_regularization=5.0, class_weight="balanced", random_state=SEED)),
            ("rf", RandomForestClassifier(
                n_estimators=300, max_depth=6, min_samples_leaf=100, max_features="sqrt",
                class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)),
            ("lr", make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000))),
        ],
        voting="soft",
    )


def make_regressor():
    return VotingRegressor(
        estimators=[
            ("hgb", HistGradientBoostingRegressor(
                max_depth=3, learning_rate=0.03, max_iter=120, min_samples_leaf=200,
                l2_regularization=5.0, random_state=SEED)),
            ("rf", RandomForestRegressor(
                n_estimators=300, max_depth=6, min_samples_leaf=150, max_features="sqrt",
                n_jobs=-1, random_state=SEED)),
        ]
    )


def winsor_bounds(y: pd.Series) -> tuple[float, float]:
    return float(y.quantile(0.01)), float(y.quantile(0.99))


def fit_models(train: pd.DataFrame):
    X = train[FEATURE_COLUMNS].values
    clf = make_classifier().fit(X, train["label"].astype(int).values)
    lo, hi = winsor_bounds(train["fwd_ret"])
    reg = make_regressor().fit(X, train["fwd_ret"].clip(lo, hi).values)
    return clf, reg, (lo, hi)


# --------------------------------------------------------------------------- evaluation
def _bucket_table(p_up: np.ndarray, fwd: np.ndarray) -> dict:
    """What actually happened after each kind of signal (classifier thresholds only)."""
    out = {}
    masks = {
        "BUY": p_up >= config.BUY_THRESHOLD,
        "HOLD": (p_up > config.SELL_THRESHOLD) & (p_up < config.BUY_THRESHOLD),
        "SELL": p_up <= config.SELL_THRESHOLD,
    }
    for name, m in masks.items():
        n = int(m.sum())
        if n == 0:
            out[name] = {"n": 0, "share_pct": 0.0, "mean_fwd_ret_pct": None, "pct_up": None}
            continue
        out[name] = {
            "n": n,
            "share_pct": round(100 * n / len(p_up), 1),
            "mean_fwd_ret_pct": round(float(fwd[m].mean() * 100), 3),
            "pct_up": round(float((fwd[m] > 0).mean() * 100), 1),
        }
    return out


def evaluate(clf, reg, bounds, train: pd.DataFrame, part: pd.DataFrame) -> dict:
    X = part[FEATURE_COLUMNS].values
    y = part["label"].astype(int).values
    fwd = part["fwd_ret"].values
    p = clf.predict_proba(X)[:, 1]
    pred_cls = (p >= 0.5).astype(int)
    pred_ret = reg.predict(X)

    base_rate_train = float(train["label"].mean())
    majority = int(base_rate_train >= 0.5)
    base_acc = float((y == majority).mean())

    res = {
        "n_samples": int(len(part)),
        "date_range": [str(part["date"].min().date()), str(part["date"].max().date())],
        "classification": {
            "accuracy": round(accuracy_score(y, pred_cls), 4),
            "baseline_majority_accuracy": round(base_acc, 4),
            "f1_up": round(f1_score(y, pred_cls, zero_division=0), 4),
            "roc_auc": round(roc_auc_score(y, p), 4),
            "brier": round(brier_score_loss(y, p), 4),
            "brier_baseline": round(brier_score_loss(y, np.full(len(y), base_rate_train)), 4),
            "log_loss": round(log_loss(y, p), 4),
            "share_up_actual_pct": round(100 * float(y.mean()), 1),
            "share_up_predicted_pct": round(100 * float(pred_cls.mean()), 1),
        },
        "regression": {
            "mae_pct": round(mean_absolute_error(fwd, pred_ret) * 100, 3),
            "mae_zero_forecast_pct": round(float(np.abs(fwd).mean() * 100), 3),
            "rmse_pct": round(float(np.sqrt(np.mean((fwd - pred_ret) ** 2)) * 100), 3),
            "directional_accuracy": round(float((np.sign(pred_ret) == np.sign(fwd)).mean()), 4),
            "rank_ic_spearman": round(float(pd.Series(pred_ret).corr(pd.Series(fwd), method="spearman")), 4),
            "mean_abs_prediction_pct": round(float(np.abs(pred_ret).mean() * 100), 3),
        },
        "signal_buckets": _bucket_table(p, fwd),
    }
    b = res["signal_buckets"]
    if b["BUY"]["n"] and b["SELL"]["n"]:
        res["buy_minus_sell_mean_fwd_ret_pct"] = round(
            b["BUY"]["mean_fwd_ret_pct"] - b["SELL"]["mean_fwd_ret_pct"], 3)
    return res


def evaluate_members(clf, part: pd.DataFrame) -> dict:
    X = part[FEATURE_COLUMNS].values
    y = part["label"].astype(int).values
    out = {}
    for name, est in clf.named_estimators_.items():
        p = est.predict_proba(X)[:, 1]
        out[name] = {"roc_auc": round(roc_auc_score(y, p), 4),
                     "accuracy": round(accuracy_score(y, (p >= 0.5).astype(int)), 4)}
    p = clf.predict_proba(X)[:, 1]
    out["ensemble"] = {"roc_auc": round(roc_auc_score(y, p), 4),
                       "accuracy": round(accuracy_score(y, (p >= 0.5).astype(int)), 4)}
    return out


def evaluate_by_group(clf, part: pd.DataFrame, key: pd.Series) -> dict:
    X = part[FEATURE_COLUMNS].values
    p = clf.predict_proba(X)[:, 1]
    d = pd.DataFrame({"k": key.values, "y": part["label"].astype(int).values, "p": p})
    return {str(k): round(float(((g["p"] >= 0.5).astype(int) == g["y"]).mean()), 4)
            for k, g in d.groupby("k")}


def _feature_importance(clf, part: pd.DataFrame) -> dict:
    """Permutation-free quick view: LogisticRegression coefficients + RF impurity importance."""
    rf = clf.named_estimators_["rf"]
    imp = pd.Series(rf.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False)
    return {k: round(float(v), 4) for k, v in imp.head(10).items()}


# --------------------------------------------------------------------------- main
def train_and_save(refresh: bool = False, fit_all: bool = False, verbose: bool = True) -> dict:
    log = print if verbose else (lambda *a, **k: None)
    warnings.filterwarnings("ignore")

    frames = load_training_frames(refresh=refresh)
    if not frames:
        raise SystemExit("No training data found (data/snapshot is empty and refresh failed).")
    panel = build_panel(frames)
    parts = split_panel(panel)
    s = split_dates(panel)
    log(f"Stocks: {len(frames)} | usable rows: {len(panel):,} | "
        f"train {len(parts['train']):,} / val {len(parts['val']):,} / test {len(parts['test']):,}")
    log(f"Splits: train < {s['val_start'].date()} | val {s['val_start'].date()}..{s['test_start'].date()} | "
        f"test >= {s['test_start'].date()}")

    # 1) validation: train-only fit
    clf_v, reg_v, bounds_v = fit_models(parts["train"])
    val_metrics = evaluate(clf_v, reg_v, bounds_v, parts["train"], parts["val"])

    # 2) shipped model: fit on train+val, evaluate on untouched test
    clf, reg, bounds = fit_models(parts["dev"])
    test_metrics = evaluate(clf, reg, bounds, parts["dev"], parts["test"])
    test_metrics["by_member"] = evaluate_members(clf, parts["test"])
    test_metrics["accuracy_by_year"] = evaluate_by_group(
        clf, parts["test"], parts["test"]["date"].dt.year)
    per_ticker = evaluate_by_group(clf, parts["test"], parts["test"]["ticker"])
    test_metrics["accuracy_by_ticker"] = per_ticker
    test_metrics["accuracy_by_ticker_mean"] = round(float(np.mean(list(per_ticker.values()))), 4)

    deployed_on = "train+val (test period never fitted)"
    if fit_all:
        clf, reg, bounds = fit_models(panel)
        deployed_on = "ALL data incl. test period (test metrics above are then in-sample for the shipped model)"

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, config.MODELS_DIR / "classifier.joblib", compress=3)
    joblib.dump(reg, config.MODELS_DIR / "regressor.joblib", compress=3)

    meta = {
        "name": "Pri-Dict pooled direction + return models",
        "trained_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "horizon_days": config.HORIZON,
        "features": FEATURE_COLUMNS,
        "tickers": sorted(frames),
        "data_range": [str(panel["date"].min().date()), str(panel["date"].max().date())],
        "data_source": "yfinance refresh" if refresh else "bundled snapshot (Close prices from the original notebook run)",
        "splits": {"val_start": str(s["val_start"].date()), "test_start": str(s["test_start"].date())},
        "deployed_fit": deployed_on,
        "winsor_bounds": bounds,
        "typical_error_pct": test_metrics["regression"]["mae_pct"],
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "models": {
            "classifier": "VotingClassifier(soft): HistGradientBoosting + RandomForest + LogisticRegression",
            "regressor": "VotingRegressor: HistGradientBoosting + RandomForest",
        },
        "top_features_rf": _feature_importance(clf, parts["test"]),
    }
    metrics = {"validation": val_metrics, "test": test_metrics}
    (config.MODELS_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    (config.MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    log("\n=== VALIDATION (train-only fit) ===")
    log(json.dumps({k: v for k, v in val_metrics.items() if k != "signal_buckets"}, indent=2))
    log("\n=== TEST (untouched) ===")
    log(json.dumps({k: v for k, v in test_metrics.items()
                    if k not in ("accuracy_by_ticker",)}, indent=2))
    log(f"\nSaved models to {config.MODELS_DIR}")
    return {"meta": meta, "metrics": metrics}
