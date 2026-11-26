# 🌡️ Time-Series Weather Temperature Forecasting

[![Python Version](https://img.shields.io/badge/Python-3.9+-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)

A rigorous, leak-free, resume-quality time-series forecasting study predicting outdoor temperature **24 hours into the future** (144 steps at 10-minute resolution) using multivariate meteorological data.

This project refactors a naive baseline implementation into a production-grade machine learning pipeline featuring leak-free chronological splitting, buffer gap windows, competitive baselines, feature and target ablation studies, and an interactive Streamlit application.

---

## 📌 Executive Summary & Key Results

> **Key Finding (Honest Baseline Comparison):**  
> On the unseen winter test segment, the simple **Persistence baseline ($T(t+24h) = T(t)$) achieved a Test MAE of 1.9785 °C**, outperforming the best neural model (**LSTM: 2.0463 °C MAE**, a -3.43% deficit). While the LSTM marginally reduced extreme variance errors (Test RMSE: 2.7317 °C vs. 2.7555 °C; R²: 0.4871 vs. 0.4781), ambient temperature exhibits strong 24-hour diurnal autocorrelation that single-station deep networks struggle to beat during winter transition periods. 
> 
> *Every metric reported below comes directly from scripts actually executed on the exact same test sequences.*

---

## 📊 Comprehensive Benchmark Results

All models and baselines were evaluated on the **exact same 7,042 unseen test windows** (November 11, 2020 to January 01, 2021). Model selection was performed strictly on validation MAE; the test set was touched once at the end.

| Category | Model / Method | Val MAE (°C) | Test MAE (°C) | Test RMSE (°C) | Test R² | vs. Persistence MAE (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | **Persistence ($T(t)$)** | — | **1.9785** | 2.7555 | 0.4781 | **0.00% (ref)** |
| **Baseline** | **24h Moving Average** | — | **2.3477** | 3.3055 | 0.2490 | -18.66% |
| **Baseline** | **Ridge Regression (L2)** | — | **2.2796** | 2.8812 | 0.4294 | -15.22% |
| **Model Comparison** | **LSTM (Production Model)** | **2.3756** | **2.0463** | **2.7317** | **0.4871** | **-3.43%** |
| **Model Comparison** | **GRU (64 units)** | 2.4182 | **2.0583** | 2.7320 | 0.4869 | -4.03% |
| **Model Comparison** | **Stacked LSTM (64 $\to$ 32)** | 2.4045 | **2.4648** | 3.1372 | 0.3235 | -24.58% |
| **Model Comparison** | **Transformer Encoder (2L/4H)** | 3.3302 | **2.9473** | 3.6834 | 0.0674 | -48.97% |
| **Feature Ablation** | **LSTM without Time Features** | 2.4144 | **2.1358** | 2.7887 | 0.4654 | -7.95% |
| **Target Ablation** | **LSTM with Residual Target** | 2.4382 | **2.2492** | 2.8567 | 0.4391 | -13.68% |
| **Resolution Option** | **Hourly LSTM (24h window)** | 2.4880 | **2.0331** | 2.7034 | 0.4951 | -3.42% |

---

## 🛠️ Problems in the Original Project & How They Were Fixed

1. **Target Scaler Leakage:**  
   *Problem:* The original notebook fit `MinMaxScaler` on the entire dataset prior to splitting, leaking test statistics into the training process.  
   *Fix:* `fit_scalers` is fit strictly on the training segment (`train_df`).
2. **Inconsistent Metrics:**  
   *Problem:* The original notebook calculated RMSE on only the first 1,000 test points while calculating MAE and R² on the full test set.  
   *Fix:* All metrics (MAE, RMSE, R²) are computed identically across the entire test set for every model and baseline.
3. **No Baseline Context:**  
   *Problem:* The reported 0.625 R² had no baseline context, obscuring whether the neural network actually added predictive value.  
   *Fix:* Persistence, 24-hour Moving Average, and Ridge regression are reported first as benchmarks.
4. **Seasonal Split Shift & Overlapping Windows:**  
   *Problem:* A single 80/20 chronological cut placed the test set entirely in winter without accounting for the fact that sliding windows straddled the split boundary.  
   *Fix:* Implemented a chronological **70% / 15% / 15%** train/val/test split with a **288-step (48-hour) gap buffer** between splits, preventing any window or 24-hour target from overlapping.
5. **Inconsistent Architecture Documentation:**  
   *Problem:* README documented a stacked 2-layer LSTM while the notebook and saved model used a single LSTM + Dense layer.  
   *Fix:* Code, documentation, and the saved model (`weather_model.keras`) are now fully aligned.
6. **Streamlit App Deficiencies:**  
   *Problem:* Prediction markers plotted at step 288 instead of real timestamps, error messages referenced `.h5` instead of `.keras`, and bare `except:` masked input bugs.  
   *Fix:* Replaced with robust CSV validation, real datetime axis plotting (`last_timestamp + 24 hours`), specific exception handling, and automated test MAE reporting from `metrics.json`.

---

## 📈 Dataset & Split Protocol

The dataset (`cleaned_weather.csv`) contains high-resolution meteorological measurements recorded at 10-minute intervals across the full calendar year of 2020 (~52.5k records).

### Features Used
- **`T`**: Ambient outdoor temperature in degrees Celsius (°C) — **Target variable (+24h)**
- **`rh`**: Relative humidity (%)
- **`p`**: Atmospheric pressure (hPa)
- **`wv`**: Wind velocity (m/s)
- **`SWDR`**: Shortwave downward solar radiation (W/m²)
- **`hour_sin` / `hour_cos`**: Engineered continuous diurnal cycle encodings

### Chronological Split Specifications

| Segment | Proportion | Row Count | Start Timestamp | End Timestamp | Mean T (°C) | Std T (°C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | **70.0%** | 36,886 | 2020-01-01 00:10 | 2020-09-13 05:10 | 11.98 °C | 7.72 °C |
| *Gap Buffer 1* | *288 steps* | *48 hours* | *2020-09-13 05:20* | *2020-09-15 05:10* | — | — |
| **Validation** | **15.0%** | 7,904 | 2020-09-15 05:20 | 2020-11-09 02:30 | 11.48 °C | 5.17 °C |
| *Gap Buffer 2* | *288 steps* | *48 hours* | *2020-11-09 02:40* | *2020-11-11 02:30* | — | — |
| **Test** | **13.9%** | 7,329 | 2020-11-11 02:40 | 2021-01-01 00:00 | 4.21 °C | 3.80 °C |

> **Seasonal Shift Note:** The training partition spans spring, summer, and early autumn (mean: 11.98 °C), while the test partition covers winter (mean: 4.21 °C). This represents a realistic non-stationary forecasting regime.

---

## 🧠 Production Model Architecture

The primary model (`weather_model.keras`), selected via minimum validation MAE (2.3756 °C), reproduces the compact single-layer recurrent architecture:

```text
Input (shape: 144, 7)  ──>  LSTM (64 units)  ──>  Dropout (0.2)  ──>  Dense (32, relu)  ──>  Dense (1, linear)
```

- **Input Dimension:** 144 historical timesteps (24 hours at 10-minute intervals) $\times$ 7 features (5 weather features + 2 diurnal cyclical encodings).
- **Recurrent Units:** 64 units with tanh activation and sigmoid recurrent activation.
- **Regularization:** 20% dropout layer to combat overfitting.
- **Dense Projection:** 32 units with ReLU activation, followed by a single linear output node.
- **Loss & Optimizer:** Mean Squared Error (MSE), Adam optimizer ($\alpha=0.001$).
- **Early Stopping:** Monitored on validation loss with patience of 3 epochs.

---

## 🔬 Diagnostic Visualizations

Diagnostic figures generated by `evaluate.py` are saved in `results/`:

1. **`results/actual_vs_predicted.png`**: Actual vs. predicted temperatures on the unseen test segment formatted on a real datetime axis.
2. **`results/residual_histogram.png`**: Prediction error distribution ($\mu = +0.02$ °C, $\sigma = 2.73$ °C) with overlaid Gaussian fit.
3. **`results/mae_by_hour.png`**: Breakdown of forecast MAE by hour of day (0–23 UTC), identifying peak error periods during morning solar transition.

---

## ⚠️ Honest Limitations

1. **Single-Year Dataset (No Inter-Annual Generalization):**  
   With only one year of data (2020), the model cannot learn year-over-year seasonal cycles. Day-of-year features were intentionally omitted because the network would memorize specific calendar dates rather than learning transferable weather dynamics.
2. **Seasonal Distribution Shift:**  
   Because the test set is deep winter (Nov 11 – Jan 01) while training is primarily spring/summer, the model is tested on cold temperature dynamics that are underrepresented in the training segment.
3. **Single-Point Point Forecast vs. Probabilistic Ensembles:**  
   The model outputs a deterministic point estimate ($\hat{T}$) rather than a full predictive distribution or confidence interval (e.g., quantile regression or conformal prediction).
4. **Dominance of Autoregressive Persistence:**  
   Weather stations exhibit strong 24-hour diurnal self-similarity. For single-step 24-hour ahead point forecasts, simple persistence remains highly competitive against multivariate deep networks.

---

## 💻 Repository Structure

```text
LSTM-Weather-Forecaster/
├── app.py                  # Streamlit web application dashboard
├── preprocess.py           # Leak-free loading, feature engineering, split & scaling
├── train.py                # Command-line training pipeline for all model architectures
├── evaluate.py             # Benchmark evaluation suite, baselines & plot generator
├── predict.py              # Standalone CLI inference module
├── sample_input.csv        # 200-row sample input for testing and Streamlit app
├── weather_model.keras     # Best trained model (selected by validation MAE)
├── scaler_x.pkl            # MinMax feature scaler (fit on train split only)
├── scaler_y.pkl            # MinMax target scaler (fit on train split only)
├── metrics.json            # Machine-readable test metrics for deployment
├── requirements.txt        # Pinned CPU dependencies (tensorflow-cpu, streamlit, etc.)
├── main.ipynb              # EDA, split verification, and visual analysis notebook
├── RESULTS.md              # Detailed per-finding report for resume citation
└── results/                # Evaluation artifacts
    ├── metrics.json        # Full experiment benchmark metrics
    ├── metrics.md          # Markdown benchmark table
    ├── actual_vs_predicted.png
    ├── residual_histogram.png
    └── mae_by_hour.png
```

---

## 🚀 Getting Started & Execution Instructions

### 1. Installation
Clone the repository and install the pinned dependencies:

```bash
git clone https://github.com/shubham11235/LSTM-Weather-Forecaster.git
cd LSTM-Weather-Forecaster
pip install -r requirements.txt
```

### 2. Preprocess & Verify Split Protocol
Inspect the 70/15/15 split, date ranges, and 288-step gap buffer:

```bash
python preprocess.py --resolution 10min
```

### 3. Train Models via CLI
Train any model architecture with custom settings:

```bash
# Train default LSTM
python train.py --model lstm --resolution 10min --target absolute --features all

# Train other architectures
python train.py --model stacked_lstm
python train.py --model gru
python train.py --model transformer

# Quick hourly training
python train.py --model lstm --resolution hourly
```

### 4. Run Full Evaluation Suite & Generate Plots
Benchmark all baselines, run ablations, evaluate the test segment once, and generate diagnostic figures:

```bash
python evaluate.py --run_all
```

### 5. Run Standalone Inference
Generate a 24-hour ahead forecast using a CSV file:

```bash
python predict.py --input sample_input.csv
```

### 6. Launch Streamlit Web Application
Launch the local web dashboard:

```bash
streamlit run app.py
```
Upload your own CSV or check **"Use bundled sample data"** in the sidebar.
