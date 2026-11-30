"""Load the saved models once and score a price history. Never trains."""
from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn

from . import config
from .decision import decide
from .features import FEATURE_COLUMNS, latest_features


class ModelNotFound(RuntimeError):
    pass


def skill_verdict(metrics: dict) -> dict:
    """Plain-language verdict computed from the measured out-of-sample metrics."""
    t = metrics["test"]
    auc = t["classification"]["roc_auc"]
    acc = t["classification"]["accuracy"]
    base = t["classification"]["baseline_majority_accuracy"]
    v_auc = metrics["validation"]["classification"]["roc_auc"]
    if auc >= 0.55 and v_auc >= 0.55:
        level = "some"
        text = "Out-of-sample AUC is above 0.55 on both validation and test."
    else:
        level = "none"
        text = (
            f"No demonstrated predictive edge: out-of-sample AUC is {auc:.3f} (0.5 = coin flip) and "
            f"accuracy {acc:.1%} vs {base:.1%} for always guessing the majority class. "
            "Treat BUY/SELL as low-conviction signals."
        )
    return {"level": level, "text": text, "test_auc": auc, "validation_auc": v_auc,
            "test_accuracy": acc, "baseline_accuracy": base}


class Predictor:
    def __init__(self, models_dir=None):
        d = models_dir or config.MODELS_DIR
        try:
            self.clf = joblib.load(d / "classifier.joblib")
            self.reg = joblib.load(d / "regressor.joblib")
            self.meta = json.loads((d / "meta.json").read_text())
            self.metrics = json.loads((d / "metrics.json").read_text())
        except FileNotFoundError as e:
            raise ModelNotFound(
                f"Model files not found in {d}. Run:  python scripts/train.py") from e
        except Exception as e:  # unpickling problems, usually a scikit-learn version change
            raise ModelNotFound(
                f"Could not load saved models ({type(e).__name__}: {e}). "
                "Re-create them for your environment with:  python scripts/train.py") from e

        saved = self.meta.get("versions", {}).get("scikit_learn")
        self.version_warning = None
        if saved and saved != sklearn.__version__:
            self.version_warning = (
                f"Models were saved with scikit-learn {saved}, you have {sklearn.__version__}. "
                "If predictions fail or look wrong, run: python scripts/train.py")
        if self.meta["features"] != FEATURE_COLUMNS:
            raise ModelNotFound("Saved models use a different feature set; run: python scripts/train.py")
        self.verdict = skill_verdict(self.metrics)

    # ------------------------------------------------------------------ scoring
    def predict(self, close: pd.Series) -> dict:
        x, as_of = latest_features(close)
        X = x[FEATURE_COLUMNS].values.reshape(1, -1).astype(float)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prob_up = float(self.clf.predict_proba(X)[0, 1])
            exp_ret = float(self.reg.predict(X)[0])
            members = {n: float(e.predict_proba(X)[0, 1]) for n, e in self.clf.named_estimators_.items()}

        last_close = float(close.iloc[-1])
        sides = [p >= 0.5 for p in members.values()]
        agreement = max(sum(sides), len(sides) - sum(sides)) / len(sides)

        d = decide(prob_up, exp_ret)
        evidence = self.metrics["test"]["signal_buckets"].get(d["action"])
        return {
            **d,
            "horizon_days": self.meta["horizon_days"],
            "as_of": str(as_of.date()),
            "last_close": round(last_close, 2),
            "expected_return_pct": round(exp_ret * 100, 3),
            "predicted_price": round(last_close * (1 + exp_ret), 2),
            "typical_error_pct": self.meta["typical_error_pct"],
            "member_prob_up": {k: round(v, 4) for k, v in members.items()},
            "model_agreement": round(agreement, 2),
            "drivers": self._drivers(X),
            "historical_evidence": {
                "period": f"{self.meta['splits']['test_start']} to {self.meta['data_range'][1]} (held-out test)",
                "action": d["action"],
                "n_signals": evidence["n"] if evidence else 0,
                "pct_up_after_signal": evidence["pct_up"] if evidence else None,
                "mean_fwd_return_pct": evidence["mean_fwd_ret_pct"] if evidence else None,
                "base_rate_pct_up": self.metrics["test"]["classification"]["share_up_actual_pct"],
            },
        }

    def _drivers(self, X: np.ndarray, top: int = 5) -> dict:
        """Exact linear attribution from the logistic-regression member (coef x standardised value)."""
        try:
            pipe = self.clf.named_estimators_["lr"]
            z = pipe.named_steps["standardscaler"].transform(X)[0]
            contrib = z * pipe.named_steps["logisticregression"].coef_[0]
            s = pd.Series(contrib, index=FEATURE_COLUMNS)
            up = s.sort_values(ascending=False).head(top)
            down = s.sort_values().head(top)
            fmt = lambda ser: [{"feature": k, "contribution": round(float(v), 3)} for k, v in ser.items()]
            return {"method": "linear member: coefficient x standardised value (log-odds)",
                    "pushing_up": [r for r in fmt(up) if r["contribution"] > 0],
                    "pushing_down": [r for r in fmt(down) if r["contribution"] < 0]}
        except Exception:
            return {"method": "unavailable", "pushing_up": [], "pushing_down": []}

    def info(self) -> dict:
        return {"meta": self.meta, "metrics": self.metrics, "verdict": self.verdict,
                "version_warning": self.version_warning}
