# Audit of the original notebook (`enhanced_stock_prediction_(2).ipynb`)

Verified by reading every code cell and the saved outputs. The repository's README describes more than the
notebook implements. Labels: **[VERIFIED]** implemented · **[PARTIAL]** implemented with a material flaw ·
**[README ONLY]** described but not present.

| Claim / component | Status | What the code actually does |
|---|---|---|
| Multi-Head Attention LSTM | **[PARTIAL]** | Architecture is defined but **never trained**: random weights, `eval()` mode, used as a feature extractor. Embeddings are random projections. |
| "TensorFlow / Keras" | **[README ONLY]** | The notebook uses **PyTorch**. |
| XGBoost / LightGBM / Random Forest, soft-voting ensemble | **[VERIFIED]** | Trained on the random-LSTM embeddings for **one stock (Reliance)**. Train acc 95-99.9 %, test acc **46-51 %** (coin flip) = heavy overfit, no skill. |
| 30+ technical indicators | **[VERIFIED]** | ~25 indicators + lags/rolling stats, but raw price *levels* (Close, SMAs, BBands, OBV...) are fed to the models (non-stationary, not comparable across stocks). |
| Market regime detection | **[PARTIAL]** | Works, but thresholds use full-sample quantiles (look-ahead). |
| Multilingual sentiment (English + Hindi) | **[PARTIAL]** | English FinBERT is real. Hindi = threshold on the *mean of an embedding vector* (meaningless). One *current* score is copied onto 7 years of history (a constant column); fallback is `np.random.normal(0, 0.1)`. |
| Monte Carlo VaR / CVaR | **[VERIFIED]** | Normal-returns simulation, 10,000 paths, 21 days. |
| SHAP explainability | **[VERIFIED]** | On a *separate* raw-feature XGBoost for 5 stocks, not on the ensemble. |
| Walk-forward CV | **[PARTIAL]** | `TimeSeriesSplit` over the random-LSTM embeddings; mean 50.5 % vs 50.7 % baseline. |
| Candlestick / correlation / sector charts, live quote table | **[VERIFIED]** | Notebook plots only; no app. |
| Train/val/test split | **[PARTIAL]** | Chronological 80/20 on Reliance only, no validation set; scaler fitted on *all* data before the split (leakage). |
| Model saving / loading | **[PARTIAL]** | Saves encoder, ensemble and a Reliance scaler with timestamps. **No loading or inference code exists.** |
| `requirements.txt`, `dataset/`, `models/`, `images/`, `outputs/` | **[README ONLY]** | Not in the repository. |
| Streamlit app, cloud deploy, trading signals, RL, Transformers | **[README ONLY]** | Listed as future work. |
| Backend / frontend / API | **[MISSING]** | None. |
| Python version | n/a | Notebook kernel: Python 3.12.4. |

## What Pri-Dict reused

Stock universe and sectors · RSI/MACD/SMA/EMA/Bollinger/ROC/volatility/lag features (as scale-free ratios) ·
Bull/Bear/Sideways regime idea (made causal) · Monte Carlo VaR/CVaR · Google News RSS headline source ·
soft-voting ensemble of gradient boosting + random forest · the real 2018-2024 Close prices embedded in the
notebook's saved Plotly output (the bundled snapshot).

## What was replaced, and why

| Replaced | Reason |
|---|---|
| Untrained attention-LSTM | It carries no learned signal; PyTorch also isn't needed to match the notebook's own accuracy. |
| XGBoost + LightGBM | Not installable in the build sandbox; scikit-learn's HistGradientBoosting (LightGBM-style) is used instead. |
| One-stock training, 80/20 split | Pooled model over 15 stocks, train / validation / test by date with label purging. |
| Constant sentiment feature | Sentiment is now shown as context only; no historical news was available to train on. |
| Look-ahead regime quantiles / full-sample scaler | Causal rolling statistics; scalers live inside pipelines fitted on training rows only. |
