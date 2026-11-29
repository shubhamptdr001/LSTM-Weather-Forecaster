"""
app.py
Streamlit web application for 24-hour ahead weather temperature forecasting.
Deployable on Streamlit Community Cloud.
"""

import os
import json
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from custom_layers import PositionalEncoding, TransformerEncoderBlock

st.set_page_config(
    page_title="24-Hour Weather Temperature Forecaster",
    page_icon="🌡️",
    layout="wide"
)

REQUIRED_FEATURES = ['T', 'rh', 'p', 'wv', 'SWDR']

@st.cache_resource
def load_assets():
    """Loads trained model, scalers, and evaluation metrics."""
    model_path = 'weather_model.keras'
    scaler_x_path = 'scaler_x.pkl'
    scaler_y_path = 'scaler_y.pkl'
    
    missing = [f for f in [model_path, scaler_x_path, scaler_y_path] if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError(f"Missing required model asset(s): {', '.join(missing)}")
        
    model = tf.keras.models.load_model(model_path)
    scaler_x = joblib.load(scaler_x_path)
    scaler_y = joblib.load(scaler_y_path)
    
    # Load evaluation metrics if available
    metrics = None
    for m_path in ['results/metrics.json', 'metrics.json']:
        if os.path.exists(m_path):
            try:
                with open(m_path) as f:
                    metrics = json.load(f)
                break
            except Exception:
                pass
                
    return model, scaler_x, scaler_y, metrics

# Main header
st.title("🌡️ 24-Hour Weather Temperature Forecaster")
st.markdown(
    "Deep learning time-series forecasting system predicting ambient temperature "
    "**24 hours into the future** using multivariate weather observations."
)

try:
    model, scaler_x, scaler_y, metrics = load_assets()
except FileNotFoundError as e:
    st.error(
        f"⚠️ **Model Assets Not Found:** {e}\n\n"
        "Please run `python evaluate.py --run_all` or `python train.py` to train and save "
        "`weather_model.keras`, `scaler_x.pkl`, and `scaler_y.pkl`."
    )
    st.stop()
except Exception as e:
    st.error(f"⚠️ Error loading model assets: {e}")
    st.stop()

# Sidebar: Model Performance Card & File Upload
st.sidebar.header("📊 Model Benchmark Specs")
if metrics:
    best_name = metrics.get('best_model', 'Trained Neural Forecaster')
    test_mae = metrics.get('best_model_test_mae', None)
    test_rmse = metrics.get('best_model_test_rmse', None)
    test_r2 = metrics.get('best_model_test_r2', None)
    pers_mae = metrics.get('persistence_test_mae', None)
    
    st.sidebar.info(f"**Model:** {best_name}")
    col_m1, col_m2 = st.sidebar.columns(2)
    if test_mae is not None:
        col_m1.metric("Test MAE", f"{test_mae:.2f} °C")
    if test_rmse is not None:
        col_m2.metric("Test RMSE", f"{test_rmse:.2f} °C")
    if test_r2 is not None:
        st.sidebar.metric("Test R²", f"{test_r2:.4f}")
    if pers_mae is not None:
        st.sidebar.caption(f"*Persistence Baseline MAE: {pers_mae:.2f} °C*")
else:
    st.sidebar.info("Model: weather_model.keras (Trained on 70/15/15 chronological split)")

st.sidebar.header("📁 Input Weather Data")
load_sample = st.sidebar.checkbox("Use bundled sample data (sample_input.csv)", value=False)

uploaded_file = None
if load_sample and os.path.exists('sample_input.csv'):
    uploaded_file = 'sample_input.csv'
    st.sidebar.success("Loaded 'sample_input.csv'")
else:
    uploaded_file = st.sidebar.file_uploader(
        "Upload weather observations CSV (requires at least 144 10-minute intervals = 24 hours):",
        type=['csv']
    )

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Failed to read CSV: {e}")
        st.stop()
        
    # 1. Validate required columns
    missing_cols = [col for col in REQUIRED_FEATURES if col not in df.columns]
    if missing_cols:
        st.error(f"Uploaded CSV is missing required columns: {', '.join(missing_cols)}")
        st.info(f"Expected columns: {', '.join(REQUIRED_FEATURES)} along with 'date'.")
        st.stop()
        
    # 2. Parse timestamps and sort
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').drop_duplicates(subset=['date'])
        df.set_index('date', inplace=True)
    elif not isinstance(df.index, pd.DatetimeIndex):
        st.warning("No 'date' column detected. Generating sequential 10-minute timestamps ending now.")
        df.index = pd.date_range(end=pd.Timestamp.now(), periods=len(df), freq='10min')
        
    # 3. Check sequence length
    seq_len = model.input_shape[1] if model.input_shape else 144
    if len(df) < seq_len:
        st.warning(f"Insufficient observations: Need at least {seq_len} rows (24 hours), but found {len(df)}.")
        st.stop()
        
    st.subheader(f"Recent Weather Observations (Last {seq_len} Timesteps)")
    st.dataframe(df[REQUIRED_FEATURES].tail(10), use_container_width=True)
    
    # 4. Feature engineering if time features were trained
    n_features_expected = scaler_x.n_features_in_
    use_time_features = (n_features_expected == 7)
    
    if use_time_features:
        hour = df.index.hour + df.index.minute / 60.0
        df['hour_sin'] = np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32)
        df['hour_cos'] = np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32)
        features_to_use = REQUIRED_FEATURES + ['hour_sin', 'hour_cos']
    else:
        features_to_use = REQUIRED_FEATURES
        
    # 5. Extract latest window
    last_window_df = df[features_to_use].tail(seq_len)
    last_window_scaled = scaler_x.transform(last_window_df.values)
    input_tensor = last_window_scaled.reshape(1, seq_len, len(features_to_use))
    
    last_timestamp = last_window_df.index[-1]
    forecast_timestamp = last_timestamp + pd.Timedelta(hours=24)
    t_current = float(df['T'].iloc[-1])
    
    # Check if target is residual
    is_residual = False
    meta_path = 'weather_model_meta.json'
    if os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                meta = json.load(f)
                is_residual = (meta.get('target') == 'residual')
        except Exception:
            pass
            
    if st.button('🔮 Generate 24-Hour Forecast', type='primary'):
        with st.spinner('Running deep learning inference...'):
            pred_scaled = model.predict(input_tensor, verbose=0)
            pred_unscaled = float(scaler_y.inverse_transform(pred_scaled)[0][0])
            predicted_temp = (t_current + pred_unscaled) if is_residual else pred_unscaled
            
        st.markdown("---")
        col_out1, col_out2, col_out3 = st.columns(3)
        col_out1.metric("Current Temperature (t)", f"{t_current:.2f} °C", help=f"Recorded at {last_timestamp}")
        delta_val = predicted_temp - t_current
        col_out2.metric(
            "Forecast Temperature (t + 24h)",
            f"{predicted_temp:.2f} °C",
            delta=f"{delta_val:+.2f} °C vs. current",
            help=f"Target forecast time: {forecast_timestamp}"
        )
        col_out3.metric("Forecast Timestamp", forecast_timestamp.strftime('%Y-%m-%d %H:%M'))
        
        # Plot with real datetime axis
        fig, ax = plt.subplots(figsize=(11, 4.5), dpi=200)
        
        # Historical 24h window
        window_timestamps = last_window_df.index
        window_temps = df['T'].loc[window_timestamps].values
        ax.plot(window_timestamps, window_temps, label="Observed Past 24 Hours", color="#1f77b4", linewidth=2)
        
        # Connect last point to prediction with dotted line for visual continuity
        ax.plot(
            [last_timestamp, forecast_timestamp],
            [t_current, predicted_temp],
            color="#d62728",
            linestyle=":",
            alpha=0.6,
            linewidth=1.2
        )
        
        # Forecast marker plotted at exact forecast timestamp
        ax.scatter(
            [forecast_timestamp],
            [predicted_temp],
            color="#d62728",
            s=120,
            zorder=5,
            label=f"Predicted (+24h): {predicted_temp:.2f}°C"
        )
        
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d\n%H:%M'))
        ax.set_ylabel("Temperature (°C)", fontsize=11, fontweight='bold')
        ax.set_xlabel("Timeline", fontsize=11, fontweight='bold')
        ax.set_title(
            f"Observed 24h Profile ({last_timestamps_fmt if 'last_timestamps_fmt' in locals() else last_timestamp.strftime('%b %d %H:%M')}) "
            f"and +24h Forecast ({forecast_timestamp.strftime('%b %d %H:%M')})",
            fontsize=12,
            pad=10
        )
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="best", frameon=True)
        plt.tight_layout()
        st.pyplot(fig)
else:
    st.info("👈 Upload a CSV file or check 'Use bundled sample data' in the sidebar to generate a 24-hour forecast.")
