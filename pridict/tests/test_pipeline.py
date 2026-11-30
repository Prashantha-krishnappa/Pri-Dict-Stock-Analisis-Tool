"""Run with:  python -m pytest -q"""
import numpy as np
import pandas as pd
import pytest

from pridict import config, data, sentiment
from pridict.decision import decide
from pridict.features import FEATURE_COLUMNS, add_targets, compute_features, market_regime
from pridict.risk import risk_metrics


def _close(n=600, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n))), index=idx)


# ------------------------------------------------------------------ features / leakage
def test_features_are_causal():
    """Feature at time t must not change if future prices change (no look-ahead)."""
    c = _close()
    full = compute_features(c)
    k = 450
    part = compute_features(c.iloc[:k])
    pd.testing.assert_frame_equal(full.iloc[:k], part, check_exact=False, rtol=1e-9, atol=1e-12)
    # and corrupting the future must not alter the past
    c2 = c.copy()
    c2.iloc[k:] *= 3
    pd.testing.assert_frame_equal(full.iloc[:k], compute_features(c2).iloc[:k], check_exact=False, rtol=1e-9, atol=1e-12)


def test_regime_is_causal_and_valid():
    c = _close(900, seed=3)
    r_full = market_regime(c)
    r_part = market_regime(c.iloc[:600])
    pd.testing.assert_series_equal(r_full.iloc[:600], r_part)
    assert set(r_full.dropna().unique()) <= {-1.0, 0.0, 1.0}


def test_feature_columns_complete():
    f = compute_features(_close())
    assert list(f.columns) == FEATURE_COLUMNS
    assert f.dropna().shape[0] > 100


def test_targets_use_future_only_in_label_columns():
    c = _close()
    t = add_targets(c, compute_features(c), horizon=5)
    i = 200
    assert t["fwd_ret"].iloc[i] == pytest.approx(c.iloc[i + 5] / c.iloc[i] - 1)
    assert t["label_end"].iloc[i] == c.index[i + 5]
    assert np.isnan(t["fwd_ret"].iloc[-1])


def test_train_val_test_split_is_chronological_and_purged():
    from pridict.training import build_panel, split_dates, split_panel
    panel = build_panel(data.load_training_frames())
    s = split_dates(panel)
    parts = split_panel(panel)
    assert parts["train"]["date"].max() < s["val_start"]
    assert parts["train"]["label_end"].max() < s["val_start"]           # no label overlap into val
    assert parts["val"]["date"].min() >= s["val_start"] and parts["val"]["label_end"].max() < s["test_start"]
    assert parts["dev"]["label_end"].max() < s["test_start"]            # shipped model never sees test labels
    assert parts["test"]["date"].min() >= s["test_start"]


# ------------------------------------------------------------------ decision / risk
def test_decision_rules():
    assert decide(0.60, 0.01)["action"] == "BUY"
    assert decide(0.40, -0.01)["action"] == "SELL"
    assert decide(0.50, 0.00)["action"] == "HOLD"
    assert decide(0.60, -0.01)["action"] == "HOLD"   # models disagree -> hold
    d = decide(0.58, 0.02)
    assert d["confidence"] == pytest.approx(0.58) and d["prob_down"] == pytest.approx(0.42)


def test_risk_metrics_sane():
    r = risk_metrics(_close(500))
    assert r["level"] in {"LOW", "MEDIUM", "HIGH"}
    assert r["var_1d_95_pct"] < 0 and r["cvar_1d_95_pct"] <= r["var_1d_95_pct"]
    assert r["mc_cvar_21d_95_pct"] <= r["mc_var_21d_95_pct"] < 0
    assert -100 < r["max_drawdown_1y_pct"] <= 0
    assert risk_metrics(_close(500)) == r  # seeded -> reproducible


# ------------------------------------------------------------------ data layer
def test_candidates_and_validation():
    assert data.candidates("tcs") == ["TCS.NS", "TCS"]
    assert data.candidates("TCS.NS") == ["TCS.NS"]
    for bad in ["", "a b$", "../etc/passwd", "x" * 30]:
        with pytest.raises(ValueError):
            data.candidates(bad)


def test_normalise_handles_yfinance_shapes():
    idx = pd.date_range("2024-01-01", periods=5, freq="D", tz="Asia/Kolkata")
    raw = pd.DataFrame({"Open": 1.0, "High": 2.0, "Low": 0.5, "Close": [1, 2, np.nan, 4, 5], "Volume": 10}, index=idx)
    out = data._normalise(raw)
    assert out.index.tz is None and len(out) == 4 and "Close" in out
    multi = raw.copy()
    multi.columns = pd.MultiIndex.from_product([raw.columns, ["TCS.NS"]])
    assert list(data._normalise(multi).columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_live_then_cache_then_stale_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=400)
    live = pd.DataFrame({"Close": np.linspace(100, 150, 400)}, index=idx)
    calls = {"n": 0}

    def fake_fetch(ticker, period=None):
        calls["n"] += 1
        return live if calls["n"] == 1 else None

    monkeypatch.setattr(data, "fetch_live", fake_fetch)
    df, meta = data.get_history("NEWCO.NS")
    assert meta["source"] == "live" and (tmp_path / "NEWCO.NS.csv").exists()
    df2, meta2 = data.get_history("NEWCO.NS")
    assert meta2["source"] == "cache" and calls["n"] == 1          # fresh cache, no new download
    # expire the cache and fail the refresh -> stale cache is used, and says so
    _age_file(tmp_path / "NEWCO.NS.csv", hours=config.CACHE_TTL_HOURS + 1)
    df3, meta3 = data.get_history("NEWCO.NS")
    assert meta3["source"] == "cache"
    assert "Live refresh failed" in (meta3["warning"] or ""), f"warning was {meta3['warning']!r}"


def _age_file(path, hours: float) -> None:
    """Make `path` look `hours` old. Uses epoch seconds, so it is independent of the local time zone
    (pd.Timestamp.now().timestamp() is NOT: it treats local time as UTC)."""
    import os
    import time
    old = time.time() - hours * 3600
    os.utime(path, (old, old))


def test_fallback_order_stale_cache_beats_snapshot_and_short_cache_is_ignored(tmp_path, monkeypatch):
    """fresh cache -> live -> stale cache -> bundled snapshot, for a ticker that HAS a snapshot."""
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(data, "fetch_live", lambda ticker, period=None: None)   # network always fails
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=300)
    cache_file = tmp_path / "TCS.NS.csv"

    # a usable but expired cache wins over the snapshot, and the warning says why
    pd.DataFrame({"Close": np.linspace(10, 20, 300)}, index=idx).to_csv(cache_file, index_label="Date")
    _age_file(cache_file, hours=config.CACHE_TTL_HOURS + 1)
    _, meta = data.get_history("TCS.NS")
    assert meta["source"] == "cache" and "Live refresh failed" in (meta["warning"] or "")

    # a cache with too little history is ignored -> falls through to the snapshot
    pd.DataFrame({"Close": np.linspace(10, 20, 50)}, index=idx[-50:]).to_csv(cache_file, index_label="Date")
    _age_file(cache_file, hours=config.CACHE_TTL_HOURS + 1)
    _, meta = data.get_history("TCS.NS")
    assert meta["source"] == "snapshot"


def test_snapshot_fallback_is_flagged_and_unknown_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(data, "fetch_live", lambda ticker, period=None: None)

    df, meta = data.get_history("TCS")
    assert (
        meta["ticker"] == "TCS.NS"
        and meta["source"] == "snapshot"
        and meta["is_stale"]
        and meta["warning"]
    )

    with pytest.raises(data.DataUnavailable):
        data.get_history("DOESNOTEXIST")

# ------------------------------------------------------------------ models
def test_models_load_and_predict_all_universe():
    from pridict.service import analyze_ticker, predictor
    p = predictor()
    assert p.meta["features"] == FEATURE_COLUMNS
    for t in config.UNIVERSE:
        r = analyze_ticker(t)
        pr = r["prediction"]
        assert 0 <= pr["prob_up"] <= 1 and pr["action"] in {"BUY", "HOLD", "SELL"}
        assert np.isfinite(pr["expected_return_pct"]) and pr["predicted_price"] > 0
        assert analyze_ticker(t)["prediction"]["prob_up"] == pr["prob_up"]   # deterministic


def test_prediction_does_not_train(monkeypatch):
    import sklearn.base
    from pridict.service import analyze_ticker
    analyze_ticker("TCS.NS")  # warm
    def boom(*a, **k): raise AssertionError("fit() called during prediction")
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    monkeypatch.setattr(RandomForestClassifier, "fit", boom)
    monkeypatch.setattr(HistGradientBoostingClassifier, "fit", boom)
    analyze_ticker("INFY.NS")


def test_backtest_as_of_hides_the_future():
    from pridict.service import analyze_ticker
    r = analyze_ticker("TCS.NS", as_of="2023-11-17")
    assert r["prediction"]["as_of"] == "2023-11-17" and r["data"]["backtest"]
    assert r["realized"] and r["realized"]["horizon_end"] > "2023-11-17"
    # prediction must equal one made from a history truncated by hand
    full, _ = data.get_history("TCS.NS")
    from pridict.service import predictor
    manual = predictor().predict(full["Close"][full.index <= "2023-11-17"])
    assert manual["prob_up"] == r["prediction"]["prob_up"]
    with pytest.raises(ValueError):
        analyze_ticker("TCS.NS", as_of="2030-01-01")
    with pytest.raises(ValueError):
        analyze_ticker("TCS.NS", as_of="2018-02-01")   # not enough warm-up history
    with pytest.raises(ValueError):
        analyze_ticker("TCS.NS", as_of="not-a-date")


# ------------------------------------------------------------------ sentiment
def test_lexicon_sentiment():
    assert sentiment.score_headline("TCS shares surge after record profit") > 0.5
    assert sentiment.score_headline("Infosys stock plunges on weak guidance, downgrade") < -0.5
    assert sentiment.score_headline("Company announces board meeting") == 0
    assert sentiment.score_headline("results not strong") < 0          # negation flips a positive word
    assert sentiment.score_headline("outlook not weak") > 0            # ...and a negative one
    assert sentiment.score_headline("शेयर में तेजी और मुनाफा") > 0       # Hindi terms


def test_rss_parsing_and_aggregation_with_injected_headlines():
    xml = "<rss><channel><item><title>A surges</title></item><item><title>B falls</title></item></channel></rss>"
    assert sentiment.parse_rss_titles(xml, 5) == ["A surges", "B falls"]
    out = sentiment.analyse("TCS.NS", headlines=[("en", "TCS surges on record profit"), ("en", "TCS gains"), ("en", "TCS faces probe")])
    assert out["available"] and out["label"] == "Positive" and out["used_in_model"] is False
    # offline: feed unavailable -> explicit "Unavailable", never a made-up number
    out = sentiment.analyse("TCS.NS")
    assert out["available"] is False and out["score"] is None


# ------------------------------------------------------------------ HTTP API
@pytest.fixture(scope="module")
def client():
    from app import create_app
    return create_app().test_client()


def test_api_endpoints(client):
    assert client.get("/api/health").get_json()["model_loaded"] is True
    assert len(client.get("/api/stocks").get_json()["stocks"]) == 15
    r = client.get("/api/predict/reliance").get_json()
    assert r["ticker"] == "RELIANCE.NS" and {"prediction", "risk", "indicators", "data", "model_skill"} <= set(r)
    h = client.get("/api/history/TCS.NS?days=60").get_json()
    assert len(h["dates"]) == len(h["close"]) == 60
    assert client.post("/api/predict", json={"ticker": "wipro"}).status_code == 200
    assert client.post("/api/predict", json={}).status_code == 400
    assert client.get("/api/predict/NOPE").status_code == 404
    assert client.get("/api/predict/TCS?as_of=bad").status_code == 400
    assert client.get("/api/model/info").get_json()["verdict"]["level"] in {"none", "some"}
    assert b"Pri-Dict" in client.get("/").data
    assert client.get("/static/app.js").status_code == 200
