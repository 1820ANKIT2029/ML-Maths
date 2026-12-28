# Module 09: Time Series & Forecasting

**PDF pp. 10–11** · 49 topics · 6 units · [Revision guide and notation](REVISION.md)

[Independent problem · One forecast or twelve updates](../exercises/README.md#09-one-forecast-or-twelve-updates) · [Create a blank notebook](../tools/PRACTICE.md) · [Proof audit](../audit/09.md)

A forecast always has an issue date. At each step ask what was known then, what quantity is being predicted, and how the answer will be scored once the outcome arrives.

## How to study

1. **Start with the note.** Follow the diagram, read the symbol table and multiply the highlighted row and column by hand. The charts are illustrative examples.
2. **Work through the lecture.** Derive the result before reading the second calculation. Use the questions to explain when the method can fail.
3. **Open the notebook in Colab.** Upload the individual notebook and use a Python CPU runtime. Each problem set includes its own small dataset or simulation, a matrix check, a plotting experiment and written exercises. The notebooks use NumPy and Matplotlib, with SciPy, statsmodels or scikit-learn in selected labs. They need no external datasets or model weights.

These are original study materials inspired by the [CS229 lecture and problem-set format](https://cs229.stanford.edu/syllabus-autumn2018.html). The architecture labs isolate mechanisms such as gating, tokenization and interpolation so you can inspect them on small examples. Code stays in the notebooks. Notebook outputs are empty for your own run.

## Suggested paths

- **First forecast** · [Chronological splits](REVISION.md#forecast-origins) → [Lag regression](notes/12_lag_regression.md) → [ARIMA](notes/01_arima.md) → [Holt–Winters](notes/06_exponential_smoothing.md)
- **Seasonality** · [Classical decomposition](notes/43_classical_decomposition.md) → [STL](notes/42_stl.md) → [Differencing](notes/48_differencing.md) → [SARIMA](notes/02_sarima.md)
- **Neural forecasting** · [Linear baselines](notes/25_linear_decomposition.md) → [Recurrent models](notes/17_recurrent_forecasting.md) → [Attention](notes/20_temporal_transformers.md) → [Foundation models](notes/27_foundation_models.md)
- **Uncertainty** · [ETS](notes/07_ets.md) → [Quantiles](notes/28_quantile_regression.md) → [Conformal intervals](notes/34_conformal.md) → [CQR](notes/29_cqr.md)
- **Monitoring** · [Control charts](notes/35_spc.md) → [Extreme values](notes/38_spot.md) → [Change points](notes/49_change_points.md)

## Further study

- [Dive into Deep Learning](https://d2l.ai/) — Read the sections on sequences and recurrent networks. What information can the hidden state retain beyond a fixed lag window?
- [TensorFlow time series project](https://dev.mrdbourke.com/tensorflow-deep-learning/) — Open Lesson 10 and check which observations enter each input window and which fall in the forecast horizon.

## Syllabus Checklist

### 1. Classical Statistical Models

- [x] a. ARIMA · [Note](notes/01_arima.md) · [Lecture](lectures/01_arima.md) · [Notebook](notebooks/01_arima.ipynb)
- [x] b. SARIMA · [Note](notes/02_sarima.md) · [Lecture](lectures/02_sarima.md) · [Notebook](notebooks/02_sarima.ipynb)
- [x] c. SARIMAX · [Note](notes/03_sarimax.md) · [Lecture](lectures/03_sarimax.md) · [Notebook](notebooks/03_sarimax.ipynb)
- [x] d. VAR · [Note](notes/04_var.md) · [Lecture](lectures/04_var.md) · [Notebook](notebooks/04_var.ipynb)
- [x] e. VARMA · [Note](notes/05_varma.md) · [Lecture](lectures/05_varma.md) · [Notebook](notebooks/05_varma.ipynb)
- [x] f. Exponential Smoothing (SES, Holt, Holt-Winters) · [Note](notes/06_exponential_smoothing.md) · [Lecture](lectures/06_exponential_smoothing.md) · [Notebook](notebooks/06_exponential_smoothing.ipynb)
- [x] g. ETS Models · [Note](notes/07_ets.md) · [Lecture](lectures/07_ets.md) · [Notebook](notebooks/07_ets.ipynb)
- [x] h. ARCH / GARCH · [Note](notes/08_arch_garch.md) · [Lecture](lectures/08_arch_garch.md) · [Notebook](notebooks/08_arch_garch.ipynb)
- [x] i. State Space Models (Kalman Filter / Smoother) · [Note](notes/09_kalman.md) · [Lecture](lectures/09_kalman.md) · [Notebook](notebooks/09_kalman.ipynb)
- [x] j. Structural Time Series (Harvey) · [Note](notes/10_structural.md) · [Lecture](lectures/10_structural.md) · [Notebook](notebooks/10_structural.ipynb)
- [x] k. Granger Causality · [Note](notes/11_granger.md) · [Lecture](lectures/11_granger.md) · [Notebook](notebooks/11_granger.ipynb)

### 2. ML-Based Forecasting

- [x] a. Linear Regression on lag features · [Note](notes/12_lag_regression.md) · [Lecture](lectures/12_lag_regression.md) · [Notebook](notebooks/12_lag_regression.ipynb)
- [x] b. Gradient Boosting (LightGBM, XGBoost) · [Note](notes/13_boosting.md) · [Lecture](lectures/13_boosting.md) · [Notebook](notebooks/13_boosting.ipynb)
- [x] c. Random Forests · [Note](notes/14_random_forests.md) · [Lecture](lectures/14_random_forests.md) · [Notebook](notebooks/14_random_forests.ipynb)
- [x] d. SVR for TS · [Note](notes/15_svr.md) · [Lecture](lectures/15_svr.md) · [Notebook](notebooks/15_svr.ipynb)
- [x] e. k-NN Regression for TS · [Note](notes/16_knn.md) · [Lecture](lectures/16_knn.md) · [Notebook](notebooks/16_knn.ipynb)

### 3. Deep Learning for Time Series

- [x] a. LSTM / GRU / BiRNN · [Note](notes/17_recurrent_forecasting.md) · [Lecture](lectures/17_recurrent_forecasting.md) · [Notebook](notebooks/17_recurrent_forecasting.ipynb)
- [x] b. TCN · [Note](notes/18_tcn.md) · [Lecture](lectures/18_tcn.md) · [Notebook](notebooks/18_tcn.ipynb)
- [x] c. WaveNet · [Note](notes/19_wavenet.md) · [Lecture](lectures/19_wavenet.md) · [Notebook](notebooks/19_wavenet.ipynb)
- [x] d. Transformers (Informer, Autoformer, FEDformer, PatchTST, iTransformer) · [Note](notes/20_temporal_transformers.md) · [Lecture](lectures/20_temporal_transformers.md) · [Notebook](notebooks/20_temporal_transformers.ipynb)
- [x] e. N-BEATS · [Note](notes/21_nbeats.md) · [Lecture](lectures/21_nbeats.md) · [Notebook](notebooks/21_nbeats.ipynb)
- [x] f. N-HiTS · [Note](notes/22_nhits.md) · [Lecture](lectures/22_nhits.md) · [Notebook](notebooks/22_nhits.ipynb)
- [x] g. TiDE · [Note](notes/23_tide.md) · [Lecture](lectures/23_tide.md) · [Notebook](notebooks/23_tide.ipynb)
- [x] h. TimesNet · [Note](notes/24_timesnet.md) · [Lecture](lectures/24_timesnet.md) · [Notebook](notebooks/24_timesnet.ipynb)
- [x] i. DLinear / NLinear · [Note](notes/25_linear_decomposition.md) · [Lecture](lectures/25_linear_decomposition.md) · [Notebook](notebooks/25_linear_decomposition.ipynb)
- [x] j. S-Mamba · [Note](notes/26_s_mamba.md) · [Lecture](lectures/26_s_mamba.md) · [Notebook](notebooks/26_s_mamba.ipynb)
- [x] k. Foundation models (TimesFM, Moirai, Chronos) · [Note](notes/27_foundation_models.md) · [Lecture](lectures/27_foundation_models.md) · [Notebook](notebooks/27_foundation_models.ipynb)

### 4. Probabilistic Forecasting

- [x] a. Quantile Regression · [Note](notes/28_quantile_regression.md) · [Lecture](lectures/28_quantile_regression.md) · [Notebook](notebooks/28_quantile_regression.ipynb)
- [x] b. CQR · [Note](notes/29_cqr.md) · [Lecture](lectures/29_cqr.md) · [Notebook](notebooks/29_cqr.ipynb)
- [x] c. DeepAR · [Note](notes/30_deepar.md) · [Lecture](lectures/30_deepar.md) · [Notebook](notebooks/30_deepar.ipynb)
- [x] d. TFT · [Note](notes/31_tft.md) · [Lecture](lectures/31_tft.md) · [Notebook](notebooks/31_tft.ipynb)
- [x] e. GP regression for TS · [Note](notes/32_gaussian_process.md) · [Lecture](lectures/32_gaussian_process.md) · [Notebook](notebooks/32_gaussian_process.ipynb)
- [x] f. MC Dropout forecasting · [Note](notes/33_mc_dropout.md) · [Lecture](lectures/33_mc_dropout.md) · [Notebook](notebooks/33_mc_dropout.ipynb)
- [x] g. Prediction Intervals via Conformal Prediction · [Note](notes/34_conformal.md) · [Lecture](lectures/34_conformal.md) · [Notebook](notebooks/34_conformal.ipynb)

### 5. Anomaly Detection in Time Series

- [x] a. SPC (CUSUM, EWMA) · [Note](notes/35_spc.md) · [Lecture](lectures/35_spc.md) · [Notebook](notebooks/35_spc.ipynb)
- [x] b. Isolation Forest on windows · [Note](notes/36_isolation_forest.md) · [Lecture](lectures/36_isolation_forest.md) · [Notebook](notebooks/36_isolation_forest.ipynb)
- [x] c. LSTM/AE reconstruction error · [Note](notes/37_reconstruction.md) · [Lecture](lectures/37_reconstruction.md) · [Notebook](notebooks/37_reconstruction.ipynb)
- [x] d. SPOT / DSPOT · [Note](notes/38_spot.md) · [Lecture](lectures/38_spot.md) · [Notebook](notebooks/38_spot.ipynb)
- [x] e. MSCRED · [Note](notes/39_mscred.md) · [Lecture](lectures/39_mscred.md) · [Notebook](notebooks/39_mscred.ipynb)
- [x] f. Spectral Residual (SR) · [Note](notes/40_spectral_residual.md) · [Lecture](lectures/40_spectral_residual.md) · [Notebook](notebooks/40_spectral_residual.ipynb)
- [x] g. MERLIN · [Note](notes/41_merlin.md) · [Lecture](lectures/41_merlin.md) · [Notebook](notebooks/41_merlin.ipynb)

### 6. Decomposition & Preprocessing

- [x] a. STL · [Note](notes/42_stl.md) · [Lecture](lectures/42_stl.md) · [Notebook](notebooks/42_stl.ipynb)
- [x] b. Classical (additive, multiplicative) · [Note](notes/43_classical_decomposition.md) · [Lecture](lectures/43_classical_decomposition.md) · [Notebook](notebooks/43_classical_decomposition.ipynb)
- [x] c. EMD / EEMD · [Note](notes/44_emd.md) · [Lecture](lectures/44_emd.md) · [Notebook](notebooks/44_emd.ipynb)
- [x] d. Wavelet Transform · [Note](notes/45_wavelet.md) · [Lecture](lectures/45_wavelet.md) · [Notebook](notebooks/45_wavelet.ipynb)
- [x] e. Fourier Transform features · [Note](notes/46_fourier.md) · [Lecture](lectures/46_fourier.md) · [Notebook](notebooks/46_fourier.ipynb)
- [x] f. Stationarity tests (ADF, KPSS, PP) · [Note](notes/47_stationarity_tests.md) · [Lecture](lectures/47_stationarity_tests.md) · [Notebook](notebooks/47_stationarity_tests.ipynb)
- [x] g. Deseasonalisation & Differencing · [Note](notes/48_differencing.md) · [Lecture](lectures/48_differencing.md) · [Notebook](notebooks/48_differencing.ipynb)
- [x] h. Change-Point Detection (PELT, BOCPD, ruptures) · [Note](notes/49_change_points.md) · [Lecture](lectures/49_change_points.md) · [Notebook](notebooks/49_change_points.ipynb)
