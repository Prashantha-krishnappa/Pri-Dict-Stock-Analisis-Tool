# Pri-Dict — AI-Based Market Analysis and Decision Support System

A working end-to-end app built on the original *Hybrid Deep Learning Framework for Indian Stock Market
Prediction* notebook. Pick an NSE stock (or type any ticker) → it retrieves price history, computes technical
indicators, runs **pre-trained saved models** and returns a **BUY / HOLD / SELL** decision with probability,
an expected 5-day move, a risk rating, market regime and news sentiment — in a browser dashboard backed by a
JSON API. Nothing is retrained at startup or per request.

> **Read this first — the model has no demonstrated edge.** On held-out 2023-2024 data the direction
> classifier scores **AUC 0.505** (0.5 = coin flip) and **49.4 % accuracy vs 55.6 % for always guessing "up"**;
> the return forecast is no better than predicting 0 %. This matches the original notebook's own saved results
> (≈ 49-51 % test accuracy). Short-horizon stock direction from price-only indicators is close to unpredictable,
> and I did not fake otherwise. The app therefore says so on every screen and mostly answers HOLD.
> Treat it as a decision-*support* demo, never as investment advice.

## Quick start

Python 3.10+ should work; it was built and tested **only on Python 3.13** (pandas 3.0, scikit-learn 1.9).

```bash
# 1. create an environment
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell:  .venv\Scripts\Activate.ps1

# 2. install
pip install -r requirements.txt      # exact tested versions: pip install -r requirements-tested.txt

# 3. run the app (loads the saved models; no training)
python app.py
```

Open **http://127.0.0.1:8000**, choose a stock, click **Analyze**.

### Windows (PowerShell), step by step

```powershell
cd D:\Project\Pri-Dict\pridict
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
pip install -r requirements-tested.txt
python -m pytest -q                   # expect: 18 passed
python app.py                         # then open http://127.0.0.1:8000
```

Please don't edit the `.py` files in Windows Notepad: it can mix tabs and spaces, which Python rejects
(`TabError`). Use VS Code or Notepad++ (set to *spaces*; the bundled `.editorconfig` already asks for 4).
You shouldn't need to edit any code to run the project.

Other commands:

```bash
python scripts/predict_cli.py TCS.NS            # prediction in the terminal
python scripts/predict_cli.py reliance --json   # full JSON
python -m pytest -q                             # 18 tests
python scripts/train.py                         # retrain from the bundled data (~30 s, offline)
python scripts/train.py --refresh               # retrain on fresh yfinance data (needs internet)
python app.py --port 9000                       # different port
```

If you see *"Models were saved with scikit-learn X"* or a model-load error, your library versions differ from
the ones used to save the models. Run `python scripts/train.py` once (about 30 seconds) to re-create them.

### Live vs offline data

| Situation | What the app uses | Shown in UI |
|---|---|---|
| Internet + `yfinance` installed | Live daily data (cached 6 h in `data/cache/`) | source `live` / `cache` |
| Offline, one of the 15 bundled stocks | Bundled snapshot, last bar **2024-12-30** | amber **Data notice** banner |
| Offline, any other ticker | Error message (no data to analyse) | red status line |

With the snapshot, the signal refers to the 5 trading days *after 2024-12-30*, not to today — the banner says
so. For current signals you need internet access and `yfinance` (included in `requirements.txt`).
Set `PRIDICT_OFFLINE=1` to forbid all network calls.

### Backtest mode (what would it have said?)

Set **Analyze as of** to a past date (e.g. `2023-11-17` for TCS). The model sees only data up to that date and
the dashboard then shows what actually happened over the next 5 trading days. It's the quickest way to see
BUY/SELL outputs and to judge the model honestly: one hit or miss proves nothing; the aggregate numbers below do.

## What the app returns

| Requirement | Where |
|---|---|
| Stock selection / any ticker | dropdown + free-text box; `tcs`, `TCS.NS`, `AAPL` all work |
| Historical data retrieval | `pridict/data.py` (live → cache → snapshot, source always reported) |
| Technical indicators | RSI, MACD, SMA/EMA, Bollinger, momentum, volatility, range position, regime (`pridict/features.py`) |
| ML prediction | pooled classifier (P(up)) + regressor (expected return), 5-trading-day horizon |
| BUY / HOLD / SELL | `pridict/decision.py` |
| Confidence / probability | P(up), confidence in the predicted direction, agreement of the 3 ensemble members |
| Basic price / return prediction | expected 5-day move, implied price, typical error band |
| News / sentiment | Google News RSS headlines, lexicon scorer (English + basic Hindi); context only |
| Basic risk | LOW / MEDIUM / HIGH by volatility, 1-day VaR/CVaR, 21-day Monte-Carlo VaR/CVaR, 1-y max drawdown |
| Saved models, no retraining | `models/classifier.joblib`, `regressor.joblib`, `meta.json`, `metrics.json` |
| Backend API | Flask, `app.py` |
| Frontend | `frontend/` (plain HTML/CSS/JS + inline SVG chart, no CDN, works offline, light/dark, mobile) |

### Decision rule

* **BUY**: P(up) ≥ 0.55 **and** expected 5-day return > 0
* **SELL**: P(up) ≤ 0.45 **and** expected 5-day return < 0
* **HOLD**: anything else (including when the classifier and the regressor disagree)

Models are class-balanced, so P(up) = 0.50 means "no edge relative to the training base rate".

## API

| Method & path | Returns |
|---|---|
| `GET /api/health` | status, model loaded, training time |
| `GET /api/stocks` | the 15 trained stocks |
| `GET /api/predict/<ticker>[?as_of=YYYY-MM-DD]` | full analysis (below) |
| `POST /api/predict` `{"ticker":"TCS.NS","as_of":"2023-11-17"}` | same; `as_of` optional |
| `GET /api/history/<ticker>?days=250[&as_of=…]` | close, SMA20/50, Bollinger series |
| `GET /api/sentiment/<ticker>` | headlines + score (or `available:false` with the reason) |
| `GET /api/model/info` | training metadata, validation/test metrics, skill verdict |

```bash
curl -s localhost:8000/api/predict/INFY | python -m json.tool | head -40
curl -s -X POST localhost:8000/api/predict -H 'Content-Type: application/json' -d '{"ticker":"wipro"}'
```

Errors are JSON: `400` bad ticker/date, `404` no data for the ticker, `503` models missing/unloadable.

## Measured performance (held out; reproduced by `scripts/train.py`)

Split by date, pooled over 15 stocks: train ≤ 2021, validation 2022, **test 2023-2024 (never fitted on)**.
Training labels whose 5-day window reaches into the next period are purged. Shipped models are fitted on
train+validation.

| | Validation (2022) | **Test (2023-24)** |
|---|---|---|
| Direction accuracy | 50.1 % | **49.4 %** |
| Always-"up"/majority baseline | 52.6 % | **55.6 %** |
| ROC AUC (0.5 = coin flip) | 0.498 | **0.505** |
| 5-day return MAE vs predicting 0 | 2.79 % vs 2.79 % | **2.26 % vs 2.27 %** |
| Rank IC (forecast vs outcome) | 0.005 | **0.006** |

After signals in the test period: BUY (n = 291) → up 60.5 % of the time; SELL (n = 550) → up 58.2 %; all days
55.6 %. The BUY−SELL spread was −0.47 % in validation and +0.36 % in test: it flips sign, i.e. noise. (Samples
are overlapping 5-day windows, so effective sample sizes are much smaller than *n*.)

I also tried 1-, 5- and 21-day horizons and a peer-relative target on validation data; none gave consistent
skill (AUC 0.49-0.53, sign-flipping on test), so the simple 5-day up/down target was kept.

## Project layout

```
app.py                  Flask backend + static frontend host
pridict/
  config.py             paths, thresholds, stock universe
  data.py               history retrieval: live / cache / bundled snapshot
  features.py           close-based indicators + causal regime  (training & inference share this code)
  training.py           pooled training, date-based split, evaluation, saving
  model.py              loads saved models, scores a price series, linear-member explanation
  decision.py           BUY / HOLD / SELL rule
  risk.py               volatility, VaR/CVaR (historical + Monte Carlo), drawdown, risk level
  sentiment.py          Google News RSS + lexicon sentiment (+ optional FinBERT)
  service.py            orchestration used by API and CLI
frontend/               index.html, style.css, app.js
models/                 classifier.joblib, regressor.joblib, meta.json, metrics.json
data/snapshot/          15 x Close-price CSVs, 2018-01-01 → 2024-12-30 (from the original notebook run)
scripts/                train.py, predict_cli.py
tests/                  18 tests incl. look-ahead, label-leakage and cache-fallback-order checks
docs/NOTEBOOK_AUDIT.md  what the original notebook really implemented vs what its README claimed
```

## How it differs from the original notebook

Full table in [`docs/NOTEBOOK_AUDIT.md`](docs/NOTEBOOK_AUDIT.md). In short:

* **Kept:** the 15-stock universe, indicator families, regime idea, Monte-Carlo VaR/CVaR, news source,
  voting ensemble of boosted trees + random forest, the 2018-2024 prices.
* **Dropped:** the attention-LSTM — it was never trained (random weights), so it contributed nothing.
* **Swapped:** XGBoost/LightGBM → scikit-learn `HistGradientBoosting` (+ RandomForest + LogisticRegression),
  because XGBoost/LightGBM/PyTorch/FastAPI could not be installed in the build environment. FastAPI → Flask
  for the same reason (I could only ship what I could run).
* **Fixed:** look-ahead in regime quantiles, scaler fitted before the split, constant "sentiment" feature,
  single-stock training, no validation set, meaningless Hindi scorer, no inference/loading code.

## Known limitations

* **No predictive edge** (see above). Do not trade on it.
* **Features are Close-only.** The bundled snapshot only has Close prices (that is all the notebook's saved
  output contains), so volume/high/low indicators (OBV, ATR, MFI, stochastic...) are not used. Training and
  live inference use identical features, so this is consistent, but richer features need a `--refresh`
  retrain with full OHLCV (not implemented — the pipeline uses only Close).
* **Sentiment is context only**, not a model input (no historical news to train on). The lexicon scorer is
  crude. Optional FinBERT: `pip install transformers torch`, then `SENTIMENT_BACKEND=finbert python app.py`
  (**untested**; downloads a model on first use).
* **Not tested in the build environment** (no internet there): the real `yfinance` download and the real Google
  News fetch. Both are covered only by mocks/fixtures and graceful-failure paths. On first run with internet,
  check one ticker; if yfinance output ever changes shape, `data._normalise` is the one place to adjust.
* The snapshot ends 2024-12-30; models were fitted through 2022 (test years held out). For a model that has seen
  more recent data run `python scripts/train.py --fit-all` (or `--refresh`).
* Flask's built-in server is for local/demo use only.
* Prices are split/dividend-adjusted by Yahoo; returns-based features are unaffected.

*Educational project. Not investment advice.*
