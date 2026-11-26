"""
preprocess.py
Data loading, cleaning, feature engineering, chronological train/val/test splitting
with non-overlapping gap buffers, scaling, and sliding window creation.
"""

import os
import argparse
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib

BASE_FEATURES = ['T', 'rh', 'p', 'wv', 'SWDR']
TIME_FEATURES = ['hour_sin', 'hour_cos']

def load_and_clean_data(file_path='cleaned_weather.csv', resolution='10min', add_time_features=True):
    """
    Loads raw weather data, sorts chronologically, removes duplicates,
    optionally resamples to hourly, and adds diurnal time features (sin/cos of hour).
    
    Parameters:
    -----------
    file_path : str
        Path to weather CSV.
    resolution : str
        '10min' (native) or 'hourly' (hourly averages).
    add_time_features : bool
        Whether to append hour_sin and hour_cos features.
        
    Returns:
    --------
    df : pd.DataFrame
        Cleaned dataframe with DatetimeIndex and selected feature columns.
    feature_cols : list of str
        List of feature column names.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file '{file_path}' not found.")
        
    df = pd.read_csv(file_path)
    if 'date' not in df.columns:
        raise ValueError("CSV must contain a 'date' column.")
        
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').drop_duplicates(subset=['date'])
    df.set_index('date', inplace=True)
    
    # Ensure all base features exist
    for col in BASE_FEATURES:
        if col not in df.columns:
            raise ValueError(f"Required feature '{col}' missing from dataset.")
            
    df = df[BASE_FEATURES].copy()
    
    # Resample if hourly requested
    if resolution == 'hourly':
        df = df.resample('1h').mean().ffill().bfill()
    else:
        df = df.ffill().bfill()
        
    feature_cols = list(BASE_FEATURES)
    
    if add_time_features:
        # 24-hour diurnal cycle representation
        hour = df.index.hour + df.index.minute / 60.0
        df['hour_sin'] = np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32)
        df['hour_cos'] = np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32)
        feature_cols.extend(TIME_FEATURES)
        
    return df, feature_cols

def split_data(df, train_ratio=0.70, val_ratio=0.15, gap=288, verbose=True):
    """
    Chronological train/val/test split with non-overlapping buffer gaps.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Cleaned dataset.
    train_ratio : float
        Proportion for training segment (e.g. 0.70).
    val_ratio : float
        Proportion for validation segment (e.g. 0.15).
    gap : int
        Number of steps to leave empty between segments (144 window + 144 horizon = 288 steps).
    verbose : bool
        Whether to print segment summary.
        
    Returns:
    --------
    train_df, val_df, test_df : pd.DataFrame tuples
    """
    n = len(df)
    train_end = int(n * train_ratio)
    val_start = train_end + gap
    val_end = val_start + int(n * val_ratio)
    test_start = val_end + gap
    test_end = n
    
    if test_start >= test_end:
        raise ValueError(f"Gap size {gap} is too large for dataset of length {n}.")
        
    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[val_start:val_end].copy()
    test_df = df.iloc[test_start:test_end].copy()
    
    if verbose:
        print("=" * 78)
        print("CHRONOLOGICAL SPLIT SUMMARY (with leakage-prevention gap)")
        print("=" * 78)
        for name, seg in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]:
            pct = len(seg) / n * 100.0
            d_start = seg.index[0].strftime('%Y-%m-%d %H:%M')
            d_end = seg.index[-1].strftime('%Y-%m-%d %H:%M')
            t_mean = seg['T'].mean()
            t_std = seg['T'].std()
            print(f"{name:<12}: {len(seg):>6} rows ({pct:>5.1f}%) | {d_start} to {d_end} | T Mean: {t_mean:>6.2f} C, Std: {t_std:>5.2f} C")
        print(f"Gap buffer between splits: {gap} steps (guarantees zero window/target overlap across splits)")
        print("=" * 78)
        
    return train_df, val_df, test_df

def fit_scalers(train_df, feature_cols, is_residual=False, seq_len=144, horizon=144):
    """
    Fits MinMaxScalers strictly on the training segment to prevent leakage.
    
    Parameters:
    -----------
    train_df : pd.DataFrame
        Training segment only.
    feature_cols : list of str
        Features to scale.
    is_residual : bool
        If True, scaler_y is fit on T(t+horizon) - T(t) residual target.
        If False, scaler_y is fit on absolute T.
    seq_len : int
        Input window length.
    horizon : int
        Forecast horizon.
        
    Returns:
    --------
    scaler_x, scaler_y : fitted MinMaxScaler instances
    """
    scaler_x = MinMaxScaler()
    scaler_x.fit(train_df[feature_cols].values)
    
    scaler_y = MinMaxScaler()
    if is_residual:
        # Fit scaler_y on training residuals: T(t + horizon) - T(t)
        num_windows = len(train_df) - seq_len - horizon + 1
        t_curr = train_df['T'].iloc[seq_len - 1 : seq_len - 1 + num_windows].values
        t_future = train_df['T'].iloc[seq_len + horizon - 1 : seq_len + horizon - 1 + num_windows].values
        residuals = t_future - t_curr
        scaler_y.fit(residuals.reshape(-1, 1))
    else:
        scaler_y.fit(train_df[['T']].values)
        
    return scaler_x, scaler_y

def save_scalers(scaler_x, scaler_y, path_x='scaler_x.pkl', path_y='scaler_y.pkl'):
    """Serializes scalers to disk."""
    joblib.dump(scaler_x, path_x)
    joblib.dump(scaler_y, path_y)

def load_scalers(path_x='scaler_x.pkl', path_y='scaler_y.pkl'):
    """Loads scalers from disk."""
    scaler_x = joblib.load(path_x)
    scaler_y = joblib.load(path_y)
    return scaler_x, scaler_y

def create_sliding_windows(df_segment, feature_cols, scaler_x, scaler_y, 
                           seq_len=144, horizon=144, is_residual=False):
    """
    Extracts sliding input sequences and corresponding forecast targets.
    
    Returns:
    --------
    X : np.ndarray, shape (N_windows, seq_len, n_features)
        Scaled input feature tensors.
    y_scaled : np.ndarray, shape (N_windows, 1)
        Scaled targets for training / MSE loss.
    y_true : np.ndarray, shape (N_windows,)
        Unscaled ground truth future temperatures in Celsius.
    t_current : np.ndarray, shape (N_windows,)
        Unscaled temperature at the end of the input window (T_t).
    timestamps : pd.DatetimeIndex
        Timestamps of the target predictions (t + horizon).
    """
    n_samples = len(df_segment)
    num_windows = n_samples - seq_len - horizon + 1
    if num_windows <= 0:
        raise ValueError(f"Segment length {n_samples} is too short for seq_len={seq_len} + horizon={horizon}.")
        
    feats_scaled = scaler_x.transform(df_segment[feature_cols].values)
    
    # Vectorized fast window extraction
    from numpy.lib.stride_tricks import sliding_window_view
    X = sliding_window_view(feats_scaled[:num_windows + seq_len - 1], window_shape=(seq_len, len(feature_cols)))[:, 0, :, :]
    
    # Target temperatures and metadata
    target_indices = np.arange(seq_len + horizon - 1, seq_len + horizon - 1 + num_windows)
    current_indices = np.arange(seq_len - 1, seq_len - 1 + num_windows)
    
    y_true = df_segment['T'].iloc[target_indices].values
    t_current = df_segment['T'].iloc[current_indices].values
    timestamps = df_segment.index[target_indices]
    
    if is_residual:
        residual_true = y_true - t_current
        y_scaled = scaler_y.transform(residual_true.reshape(-1, 1))
    else:
        y_scaled = scaler_y.transform(y_true.reshape(-1, 1))
        
    return X, y_scaled, y_true, t_current, timestamps

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Preprocess weather time-series data.")
    parser.add_argument('--data_path', type=str, default='cleaned_weather.csv')
    parser.add_argument('--resolution', type=str, choices=['10min', 'hourly'], default='10min')
    parser.add_argument('--no_time_features', action='store_true', help='Exclude hour_sin/cos')
    args = parser.parse_args()
    
    gap = 288 if args.resolution == '10min' else 48
    seq_len = 144 if args.resolution == '10min' else 24
    horizon = 144 if args.resolution == '10min' else 24
    
    print(f"Loading data (resolution={args.resolution}, add_time={not args.no_time_features})...")
    df, features = load_and_clean_data(args.data_path, resolution=args.resolution, add_time_features=not args.no_time_features)
    print(f"Cleaned dataset: {len(df)} records, features: {features}")
    
    train_df, val_df, test_df = split_data(df, gap=gap)
    scaler_x, scaler_y = fit_scalers(train_df, features, is_residual=False, seq_len=seq_len, horizon=horizon)
    save_scalers(scaler_x, scaler_y)
    
    X_train, y_train, y_tr_true, _, _ = create_sliding_windows(train_df, features, scaler_x, scaler_y, seq_len, horizon)
    X_val, y_val, y_val_true, _, _ = create_sliding_windows(val_df, features, scaler_x, scaler_y, seq_len, horizon)
    X_test, y_test, y_test_true, _, _ = create_sliding_windows(test_df, features, scaler_x, scaler_y, seq_len, horizon)
    
    print(f"Windows created:")
    print(f"  Train: X={X_train.shape}, y={y_train.shape}")
    print(f"  Val:   X={X_val.shape}, y={y_val.shape}")
    print(f"  Test:  X={X_test.shape}, y={y_test.shape}")
