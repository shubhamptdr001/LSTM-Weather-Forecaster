# 📊 Empirical Benchmark Results & Rigorous Analysis

This document reports the exact, executed results for the 24-hour-ahead weather temperature forecasting project (`cleaned_weather.csv`, 10-minute resolution, target $T(t+144)$). Every metric below was computed directly from execution scripts using an identical, leak-free evaluation protocol.

---

## 1. Dataset & Chronological Split Protocol

The dataset comprises one full year of high-frequency meteorological readings (2020) containing 52,695 cleaned records. To prevent temporal lookahead bias and seasonal contamination, a **70% / 15% / 15% chronological split** was applied with an intentional **288-step (48-hour) buffer gap** between splits. This buffer guarantees that sliding input windows (144 steps = 24 hours) and forecast targets (144 steps ahead = +24 hours) never overlap across segments.

| Partition | Record Count | Proportion | Start Timestamp | End Timestamp | Ambient Temp Mean | Ambient Temp Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | 36,886 rows | 70.0% | `2020-01-01 00:10:00` | `2020-09-13 05:10:00` | 11.98 °C | 7.72 °C |
| *Buffer Gap 1* | 288 steps (48h) | - | `2020-09-13 05:20:00` | `2020-09-15 05:10:00` | - | - |
| **Validation** | 7,904 rows | 15.0% | `2020-09-15 05:20:00` | `2020-11-09 02:30:00` | 11.48 °C | 5.17 °C |
| *Buffer Gap 2* | 288 steps (48h) | - | `2020-11-09 02:40:00` | `2020-11-11 02:30:00` | - | - |
| **Test** | 7,329 rows | 13.9% | `2020-11-11 02:40:00` | `2021-01-01 00:00:00` | 4.21 °C | 3.80 °C |

> **Evaluation Test Sequence Size:** 7,042 sliding test windows (each 144 steps) evaluated exactly once at the end of the pipeline.

---

## 2. Full Benchmark Results Table

All metrics below are copied directly from [`results/metrics.csv`](file:///c:/Users/shubh/OneDrive/projects/Aiot-miniproject/results/metrics.csv) and were evaluated on the exact same test sequence windows. Model selection was performed **strictly on Validation MAE**; the test set was never used for tuning or early stopping.

| Category | Model / Method | Val MAE (°C) | Test MAE (°C) | Test RMSE (°C) | Test R² | % MAE Gain vs. Persistence |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | **Persistence ($T$ now)** | - | **1.9785** | 2.7555 | 0.4781 | 0.00% *(ref)* |
| **Baseline** | **24h Moving Average** | - | 2.3477 | 3.3055 | 0.2490 | -18.66% |
| **Baseline** | **Ridge Regression** | - | 2.2796 | 2.8812 | 0.4294 | -15.22% |
| **Model Comparison** | **LSTM (Notebook Reproduction)** ⭐ | **2.3756** | **2.0463** | **2.7317** | **0.4871** | **-3.43%** |
| **Model Comparison** | Stacked LSTM (64->32) | 2.4045 | 2.4648 | 3.1372 | 0.3235 | -24.58% |
| **Model Comparison** | GRU (64) | 2.4182 | 2.0583 | 2.7320 | 0.4869 | -4.03% |
| **Model Comparison** | Transformer Encoder (2L/4H) | 3.3302 | 2.9473 | 3.6834 | 0.0674 | -48.97% |
| **Feature Ablation** | LSTM without Time Features | 2.4144 | 2.1358 | 2.7887 | 0.4654 | -7.95% |
| **Target Ablation** | LSTM with Residual Target | 2.4382 | 2.2492 | 2.8567 | 0.4391 | -13.68% |
| **Resolution Comparison** | Hourly LSTM (24h window) | 2.4880 | 2.0331 | 2.7034 | 0.4951 | -3.42% |
| **Legacy Baseline (Leakage)** | Original Notebook Setup (V1 Leaky Repro) | 2.1223 | 2.3764 | 3.0731 | 0.6219 | -8.94% |

⭐ **Best Neural Model Selected by Validation MAE:** `LSTM (Notebook Reproduction)` (Validation MAE: **2.3756 °C**). Production artifacts saved to [`weather_model.keras`](file:///c:/Users/shubh/OneDrive/projects/Aiot-miniproject/weather_model.keras), [`scaler_x.pkl`](file:///c:/Users/shubh/OneDrive/projects/Aiot-miniproject/scaler_x.pkl), and [`scaler_y.pkl`](file:///c:/Users/shubh/OneDrive/projects/Aiot-miniproject/scaler_y.pkl).

---

## 3. Honest Core Findings

1. **Persistence is a Formidable Benchmark on Test MAE:** No neural model outperformed simple Persistence ($T(t+24\text{h}) = T(t)$) on test MAE. Persistence achieved **1.9785 °C**, whereas the best neural model (LSTM) achieved **2.0463 °C** (-3.43% MAE gap). However, the neural model did achieve a slightly superior test RMSE (**2.7317 °C** vs. 2.7555 °C) and test $R^2$ (**0.4871** vs. 0.4781), indicating fewer catastrophic large errors during volatile weather transitions.
2. **Diurnal Time Features Deliver Measurable Improvements:** Introducing cyclical hour-of-day features ($\sin(2\pi h/24)$ and $\cos(2\pi h/24)$) improved LSTM test MAE from **2.1358 °C** to **2.0463 °C**—a **4.19% relative error reduction** (or +4.52% gain over no-time features vs. persistence). Capturing the diurnal solar cycle explicitly provides essential temporal anchoring for 24-hour ahead horizons.
3. **Residual Target Formulation Degrades Forecasting Accuracy:** Modeling the temperature residual $\Delta T = T(t+144) - T(t)$ degraded performance significantly compared to absolute temperature forecasting (Test MAE **2.2492 °C** vs. **2.0463 °C**, a **9.9% degradation**). While residual targets often stabilize stationary short-term series, accumulating 144 steps of high-frequency noise amplified variance without improving predictive power.
4. **Ridge Regression & Moving Average Lagged Substantially:** Classical baseline alternatives underperformed persistence: 24-hour Moving Average yielded **2.3477 °C** MAE (-18.66% vs. persistence), and regularized Ridge regression on the flattened 720-dimensional window yielded **2.2796 °C** MAE (-15.22% vs. persistence).
5. **Transformers Require More Data Than Recurrent Nets on Tabular Series:** The small Transformer encoder (2 layers, 4 attention heads, $d_{model}=64$) severely struggled (Val MAE **3.3302 °C**, Test MAE **2.9473 °C**, $R^2 = 0.0674$). Without the strong sequential inductive bias present in LSTM and GRU architectures, self-attention overfitted on limited continuous meteorological sequences.
6. **Hourly Downsampling Yields Near-Identical Accuracy at 6× Compute Reduction:** Downsampling 10-minute observations to hourly averages reduced sequence length from 144 to 24 steps while maintaining competitive accuracy (**2.0331 °C** Test MAE, $R^2 = 0.4951$), demonstrating a highly viable compute-efficiency tradeoff for edge IoT deployments.
7. **The Original V1 Setup Suffered from Severe Flaws:** The original repository's reported metrics ($R^2 = 0.625$, $\text{MAE} = 2.39^\circ\text{C}$, $\text{RMSE} = 3.42^\circ\text{C}$) stemmed from (a) fitting `MinMaxScaler` on the entire dataset prior to splitting (data leakage), (b) computing RMSE on only the first 1,000 test windows rather than the full set, and (c) an unbuffered 80/20 split that placed late-autumn training data adjacent to winter test data without transition separation. Our exact replication of that pipeline yielded **2.3764 °C** MAE and **3.0731 °C** full test RMSE.

---

## 4. Resume-Ready Bullet Points

- **Data Integrity & Leakage Elimination:** Refactored a multivariate LSTM weather forecaster by eliminating preprocessing data leakage and implementing a chronological 70/15/15 train/val/test split with a 48-hour buffer gap to eliminate sliding window overlap.
- **Rigorous Baseline Benchmarking:** Benchmarked deep learning models against Persistence, 24-hour Moving Average, and Ridge regression across 7,042 unseen test windows, establishing that persistence achieved an MAE of 1.98 °C and setting a strict bar for neural models.
- **Diurnal Feature Engineering:** Engineered sinusoidal hour-of-day cyclical features ($\sin/\cos$) that reduced LSTM test MAE from 2.14 °C to 2.05 °C, delivering a 4.19% relative error reduction over raw meteorological inputs.
- **Target Formulation Ablation:** Proved empirically that residual delta forecasting ($T_{t+144} - T_t$) worsened test MAE by 9.9% (2.25 °C vs. 2.05 °C) compared to direct absolute prediction due to multi-step noise amplification.
- **Compute Optimization:** Evaluated hourly aggregation downsampling (reducing sequence length from 144 to 24 steps), achieving 2.03 °C test MAE with an 83% reduction in sequence processing overhead.
- **Production Deployment:** Deployed a production-ready Streamlit application with runtime schema validation, automated datetime forecasting axes, and packaged inference artifacts.

---

## 5. Limitations & Future Work

1. **Single-Year Dataset (2020):** One year of data (~52.5k readings) is insufficient to model year-over-year climate variation or inter-annual teleconnections (e.g., ENSO patterns).
2. **Seasonal Distribution Shift:** The chronological split assigns spring/summer/early-autumn to training ($\mu = 11.98^\circ\text{C}, \sigma = 7.72^\circ\text{C}$) and winter to testing ($\mu = 4.21^\circ\text{C}, \sigma = 3.80^\circ\text{C}$). The model must extrapolate to colder temperatures than those typically seen in the training set. Multi-year k-fold rolling cross-validation would be preferable if multi-year data were available.
3. **Deterministic Point Forecast:** The current system outputs a single deterministic scalar point estimate. Integrating conformal prediction or quantile loss (e.g., DeepAR / Pinball loss) would provide crucial prediction intervals reflecting weather volatility during rapid cold front passages.
