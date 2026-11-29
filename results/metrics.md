# Model Performance & Baseline Benchmark Results

All metrics computed on the exact same unseen test segment (2020-11-11 to 2021-01-01, 7,042 windows at 10-minute resolution).
Train/Val/Test split protocol: Chronological 70% / 15% / 15% with a 288-step (48-hour) leakage buffer.

| Category | Model / Method | Val MAE (°C) | Test MAE (°C) | Test RMSE (°C) | Test R² | vs. Persistence MAE (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline | **Persistence (T now)** | - | **1.9785** | 2.7555 | 0.4781 | 0.00% (ref) |
| Baseline | **24h Moving Average** | - | **2.3477** | 3.3055 | 0.2490 | -18.66% |
| Baseline | **Ridge Regression** | - | **2.2796** | 2.8812 | 0.4294 | -15.22% |
| Model Comparison | **LSTM (Notebook Reproduction)** | 2.3756 | **2.0463** | 2.7317 | 0.4871 | -3.43% |
| Model Comparison | **Stacked LSTM (64->32)** | 2.4045 | **2.4648** | 3.1372 | 0.3235 | -24.58% |
| Model Comparison | **GRU (64)** | 2.4182 | **2.0583** | 2.7320 | 0.4869 | -4.03% |
| Model Comparison | **Transformer Encoder** | 3.3302 | **2.9473** | 3.6834 | 0.0674 | -48.97% |
| Feature Ablation | **LSTM without Time Features** | 2.4144 | **2.1358** | 2.7887 | 0.4654 | -7.95% |
| Target Ablation | **LSTM with Residual Target** | 2.4382 | **2.2492** | 2.8567 | 0.4391 | -13.68% |
| Resolution Comparison | **Hourly LSTM (24h window)** | 2.4880 | **2.0331** | 2.7034 | 0.4951 | -3.42% |
| Legacy Baseline (Leakage) | **Original Notebook Setup (V1 Leaky Repro)** | 2.1223 | **2.3764** | 3.0731 | 0.6219 | -8.94% |
