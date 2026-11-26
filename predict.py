"""
predict.py
Standalone inference module for 24-hour ahead temperature prediction.
Loads trained model, scalers, validates input data, and produces forecasts.
"""

import os
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

REQUIRED_BASE_FEATURES = ['T', 'rh', 'p', 'wv', 'SWDR']

def load_inference_assets(model_path='weather_model.keras', scaler_x_path='scaler_x.pkl', scaler_y_path='scaler_y.pkl'):
    """Loads trained Keras model and MinMax scalers."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file '{model_path}' not found. Please run training first.")
    if not os.path.exists(scaler_x_path) or not os.path.exists(scaler_y_path):
        raise FileNotFoundError("Scaler files ('scaler_x.pkl', 'scaler_y.pkl') not found.")
        
    model = tf.keras.models.load_model(model_path)
    scaler_x = joblib.load(scaler_x_path)
    scaler_y = joblib.load(scaler_y_path)
    return model, scaler_x, scaler_y

def predict_future_temp(csv_file_path, model_path='weather_model.keras', scaler_x_path='scaler_x.pkl', scaler_y_path='scaler_y.pkl'):
    """
    Predicts temperature 24 hours in the future using the last 24 hours of observations.
    
    Parameters:
    -----------
    csv_file_path : str
        Path to CSV file with at least 144 rows and required weather features.
        
    Returns:
    --------
    predicted_temp : float
        Predicted temperature in degrees Celsius at t + 24h.
    last_timestamp : pd.Timestamp
        Timestamp of the last observation in the window.
    forecast_timestamp : pd.Timestamp
        Exact timestamp of the prediction (last_timestamp + 24 hours).
    """
    df = pd.read_csv(csv_file_path)
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date')
        df.set_index('date', inplace=True)
    elif not isinstance(df.index, pd.DatetimeIndex):
        # Generate dummy timestamp index if absent
        df.index = pd.date_range(end=pd.Timestamp.now(), periods=len(df), freq='10min')
        
    for col in REQUIRED_BASE_FEATURES:
        if col not in df.columns:
            raise ValueError(f"Input data is missing required feature column '{col}'.")
            
    model, scaler_x, scaler_y = load_inference_assets(model_path, scaler_x_path, scaler_y_path)
    n_features_expected = scaler_x.n_features_in_
    
    # Check if time features were used during training
    use_time_features = (n_features_expected == 7)
    if use_time_features:
        hour = df.index.hour + df.index.minute / 60.0
        df['hour_sin'] = np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32)
        df['hour_cos'] = np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32)
        feature_cols = REQUIRED_BASE_FEATURES + ['hour_sin', 'hour_cos']
    else:
        feature_cols = REQUIRED_BASE_FEATURES
        
    seq_len = model.input_shape[1]
    if len(df) < seq_len:
        raise ValueError(f"Input CSV must contain at least {seq_len} rows of data (got {len(df)}).")
        
    last_window_df = df[feature_cols].tail(seq_len)
    last_timestamp = last_window_df.index[-1]
    forecast_timestamp = last_timestamp + pd.Timedelta(hours=24)
    t_current = float(df['T'].iloc[-1])
    
    scaled_window = scaler_x.transform(last_window_df.values)
    input_tensor = scaled_window.reshape(1, seq_len, len(feature_cols))
    
    pred_scaled = model.predict(input_tensor, verbose=0)
    pred_unscaled = float(scaler_y.inverse_transform(pred_scaled)[0][0])
    
    # Check if target was residual
    meta_path = model_path.replace('.keras', '_meta.json')
    is_residual = False
    if os.path.exists(meta_path):
        import json
        with open(meta_path) as f:
            meta = json.load(f)
            is_residual = (meta.get('target') == 'residual')
            
    if is_residual:
        predicted_temp = t_current + pred_unscaled
    else:
        predicted_temp = pred_unscaled
        
    return predicted_temp, last_timestamp, forecast_timestamp

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run temperature forecasting inference on a CSV file.")
    parser.add_argument('--input', type=str, default='cleaned_weather.csv', help='Input CSV file')
    parser.add_argument('--model', type=str, default='weather_model.keras', help='Trained Keras model')
    args = parser.parse_args()
    
    try:
        pred, last_ts, forecast_ts = predict_future_temp(args.input, model_path=args.model)
        print("=" * 60)
        print("WEATHER TEMPERATURE FORECAST (+24 Hours)")
        print("=" * 60)
        print(f"Last observation timestamp : {last_ts}")
        print(f"Forecast target timestamp  : {forecast_ts}")
        print(f"Predicted Temperature      : {pred:.2f} °C")
        print("=" * 60)
    except Exception as e:
        print(f"Inference error: {e}")
