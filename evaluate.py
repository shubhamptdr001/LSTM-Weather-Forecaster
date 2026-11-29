"""
evaluate.py
Evaluates all baselines, neural model architectures, and ablation experiments.
Computes MAE, RMSE, R2, and % MAE improvement over persistence on the identical test windows.
Generates:
- results/metrics.json
- results/metrics.md
- results/actual_vs_predicted.png (proper datetime axis)
- results/residual_histogram.png (error distribution and bias)
- results/mae_by_hour.png (error breakdown across 24 hours)
- weather_model.keras (best model by validation MAE)
- metrics.json (at root for Streamlit app)
"""

import os
import shutil
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import tensorflow as tf
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from custom_layers import PositionalEncoding, TransformerEncoderBlock
from preprocess import (
    load_and_clean_data, split_data, fit_scalers, 
    save_scalers, load_scalers, create_sliding_windows
)
from train import train_model

def evaluate_metrics(y_true, y_pred, pers_mae=None):
    """Computes regression metrics and improvement over persistence."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    
    improvement = None
    if pers_mae is not None and pers_mae > 0:
        improvement = float(((pers_mae - mae) / pers_mae) * 100.0)
        
    return {
        'mae': round(mae, 4),
        'rmse': round(rmse, 4),
        'r2': round(r2, 4),
        'pct_improvement': round(improvement, 2) if improvement is not None else 0.0
    }

def run_baselines(train_df, test_df, seq_len=144, horizon=144):
    """
    Computes baselines on the exact same test sequences:
    1. Persistence: T(t)
    2. 24h Moving Average: mean(T in past 24h)
    3. Ridge Regression: Ridge(alpha=1.0) on flattened window
    """
    base_features = ['T', 'rh', 'p', 'wv', 'SWDR']
    scaler_x, scaler_y = fit_scalers(train_df, base_features, is_residual=False, seq_len=seq_len, horizon=horizon)
    
    # Train windows for Ridge
    X_train, y_train, _, _, _ = create_sliding_windows(
        train_df, base_features, scaler_x, scaler_y, 
        seq_len=seq_len, horizon=horizon, is_residual=False
    )
    # Test windows
    X_test, y_test, y_test_true, t_curr_test, timestamps = create_sliding_windows(
        test_df, base_features, scaler_x, scaler_y, 
        seq_len=seq_len, horizon=horizon, is_residual=False
    )
    
    # 1. Persistence
    pred_persistence = t_curr_test
    pers_metrics = evaluate_metrics(y_test_true, pred_persistence)
    pers_mae = pers_metrics['mae']
    pers_metrics['pct_improvement'] = 0.0
    
    # 2. 24h Moving Average
    from numpy.lib.stride_tricks import sliding_window_view
    num_windows = len(test_df) - seq_len - horizon + 1
    t_raw = test_df['T'].iloc[:num_windows + seq_len - 1].values
    pred_ma = sliding_window_view(t_raw, window_shape=seq_len).mean(axis=1)
    ma_metrics = evaluate_metrics(y_test_true, pred_ma, pers_mae=pers_mae)
    
    # 3. Ridge Regression
    X_train_flat = X_train.reshape(len(X_train), -1)
    X_test_flat = X_test.reshape(len(X_test), -1)
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_flat, y_train.flatten())
    pred_ridge_scaled = ridge.predict(X_test_flat).reshape(-1, 1)
    pred_ridge = scaler_y.inverse_transform(pred_ridge_scaled).flatten()
    ridge_metrics = evaluate_metrics(y_test_true, pred_ridge, pers_mae=pers_mae)
    
    results = {
        'Persistence (T now)': {**pers_metrics, 'type': 'Baseline', 'description': 'Predicts T(t+24h) = T(t)'},
        '24h Moving Average': {**ma_metrics, 'type': 'Baseline', 'description': 'Mean temperature over past 24h window'},
        'Ridge Regression': {**ridge_metrics, 'type': 'Baseline', 'description': 'L2 linear regression on flattened 144x5 window'}
    }
    
    predictions = {
        'Persistence': pred_persistence,
        'Moving_Average': pred_ma,
        'Ridge': pred_ridge,
        'y_true': y_test_true,
        'timestamps': timestamps
    }
    
    return results, pers_mae, predictions

def generate_plots(y_true, y_pred, timestamps, model_name, output_dir='results'):
    """Generates professional diagnostic plots with proper time axis formatting."""
    os.makedirs(output_dir, exist_ok=True)
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    # 1. Actual vs Predicted on Test Segment (proper datetime axis)
    fig, ax = plt.subplots(figsize=(14, 5), dpi=300)
    # Plot a representative high-resolution 2-week slice and the full test trend
    ax.plot(timestamps, y_true, label='Actual Temperature (Ground Truth)', color='#1f77b4', linewidth=1.2, alpha=0.9)
    ax.plot(timestamps, y_pred, label=f'Forecast (+24h): {model_name}', color='#d62728', linewidth=1.2, linestyle='--', alpha=0.85)
    
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d\n%Y'))
    ax.set_ylabel('Temperature (°C)', fontsize=11, fontweight='bold')
    ax.set_xlabel('Forecast Timestamp (t + 24 hours)', fontsize=11, fontweight='bold')
    ax.set_title(f'24-Hour Ahead Weather Forecast: Actual vs. Predicted on Unseen Test Segment\nModel: {model_name}', fontsize=12, pad=12)
    ax.legend(frameon=True, loc='upper right')
    plt.tight_layout()
    plot1_path = os.path.join(output_dir, 'actual_vs_predicted.png')
    fig.savefig(plot1_path)
    plt.close(fig)
    print(f"Saved: {plot1_path}")
    
    # 2. Residual Histogram (Error Distribution)
    residuals = y_true - y_pred
    mean_err = np.mean(residuals)
    std_err = np.std(residuals)
    
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    n_bins = 50
    ax.hist(residuals, bins=n_bins, density=True, color='#2ca02c', alpha=0.65, edgecolor='black', linewidth=0.5)
    
    # Overlay Gaussian curve
    x_grid = np.linspace(min(residuals), max(residuals), 200)
    norm_pdf = (1.0 / (std_err * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_grid - mean_err) / std_err) ** 2)
    ax.plot(x_grid, norm_pdf, color='#d62728', linewidth=1.8, label=f'Normal Fit (μ={mean_err:+.2f}°C, σ={std_err:.2f}°C)')
    
    ax.axvline(0, color='black', linestyle=':', linewidth=1.2)
    ax.axvline(mean_err, color='red', linestyle='--', linewidth=1.2, label=f'Mean Bias: {mean_err:+.2f}°C')
    ax.set_xlabel('Prediction Residual (Actual - Predicted) [°C]', fontsize=11, fontweight='bold')
    ax.set_ylabel('Probability Density', fontsize=11, fontweight='bold')
    ax.set_title(f'Test Residual Error Distribution ({model_name})', fontsize=12, pad=12)
    ax.legend(frameon=True, loc='upper right')
    plt.tight_layout()
    plot2_path = os.path.join(output_dir, 'residual_histogram.png')
    fig.savefig(plot2_path)
    plt.close(fig)
    print(f"Saved: {plot2_path}")
    
    # 3. MAE by Hour of Day
    df_err = pd.DataFrame({
        'error': np.abs(residuals),
        'hour': timestamps.hour
    })
    mae_by_hour = df_err.groupby('hour')['error'].mean()
    
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=300)
    bars = ax.bar(mae_by_hour.index, mae_by_hour.values, color='#3b528b', edgecolor='black', linewidth=0.6, alpha=0.85)
    ax.set_xticks(range(24))
    ax.set_xlabel('Hour of Day (UTC)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Mean Absolute Error (°C)', fontsize=11, fontweight='bold')
    ax.set_title(f'Forecasting MAE by Hour of Day (Diurnal Error Profile)', fontsize=12, pad=12)
    ax.axhline(np.mean(mae_by_hour.values), color='red', linestyle='--', linewidth=1.2, label=f'Average MAE: {np.mean(mae_by_hour.values):.2f}°C')
    ax.set_ylim(0, max(mae_by_hour.values) * 1.25)
    
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f'{h:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=7.5)
                    
    ax.legend(frameon=True, loc='upper right')
    plt.tight_layout()
    plot3_path = os.path.join(output_dir, 'mae_by_hour.png')
    fig.savefig(plot3_path)
    plt.close(fig)
    print(f"Saved: {plot3_path}")

    # 4. Composite Best Model Diagnostic Plot: results/best_model_plots.png
    fig_comp = plt.figure(figsize=(15, 10), dpi=200)
    gs = fig_comp.add_gridspec(2, 2, height_ratios=[1.2, 1])

    # Top: Actual vs Predicted
    ax1 = fig_comp.add_subplot(gs[0, :])
    ax1.plot(timestamps, y_true, label='Actual Temperature (Ground Truth)', color='#1f77b4', linewidth=1.2, alpha=0.9)
    ax1.plot(timestamps, y_pred, label=f'Forecast (+24h): {model_name}', color='#d62728', linewidth=1.2, linestyle='--', alpha=0.85)
    ax1.xaxis.set_major_locator(mdates.DayLocator(interval=5))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %d\n%Y'))
    ax1.set_ylabel('Temperature (°C)', fontsize=11, fontweight='bold')
    ax1.set_xlabel('Forecast Timestamp (t + 24 hours)', fontsize=11, fontweight='bold')
    ax1.set_title(f'24-Hour Ahead Weather Forecast: Actual vs. Predicted on Unseen Test Segment\nModel: {model_name}', fontsize=12, pad=10)
    ax1.legend(frameon=True, loc='upper right')
    ax1.grid(True, linestyle='--', alpha=0.5)

    # Bottom Left: Residual Distribution
    ax2 = fig_comp.add_subplot(gs[1, 0])
    ax2.hist(residuals, bins=50, density=True, color='#2ca02c', alpha=0.65, edgecolor='black', linewidth=0.5)
    ax2.plot(x_grid, norm_pdf, color='#d62728', linewidth=1.8, label=f'Normal Fit (μ={mean_err:+.2f}°C, σ={std_err:.2f}°C)')
    ax2.axvline(0, color='black', linestyle=':', linewidth=1.2)
    ax2.axvline(mean_err, color='red', linestyle='--', linewidth=1.2, label=f'Mean Bias: {mean_err:+.2f}°C')
    ax2.set_xlabel('Prediction Residual (Actual - Predicted) [°C]', fontsize=10, fontweight='bold')
    ax2.set_ylabel('Probability Density', fontsize=10, fontweight='bold')
    ax2.set_title(f'Test Residual Error Distribution ({model_name})', fontsize=11, pad=10)
    ax2.legend(frameon=True, loc='upper right')
    ax2.grid(True, linestyle='--', alpha=0.5)

    # Bottom Right: MAE by Hour of Day
    ax3 = fig_comp.add_subplot(gs[1, 1])
    bars = ax3.bar(mae_by_hour.index, mae_by_hour.values, color='#3b528b', edgecolor='black', linewidth=0.6, alpha=0.85)
    ax3.set_xticks(range(24))
    ax3.set_xlabel('Hour of Day (UTC)', fontsize=10, fontweight='bold')
    ax3.set_ylabel('Mean Absolute Error (°C)', fontsize=10, fontweight='bold')
    ax3.set_title('Forecasting MAE by Hour of Day (Diurnal Error Profile)', fontsize=11, pad=10)
    ax3.axhline(np.mean(mae_by_hour.values), color='red', linestyle='--', linewidth=1.2, label=f'Mean MAE: {np.mean(mae_by_hour.values):.2f}°C')
    ax3.legend(frameon=True, loc='upper right')
    ax3.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    best_plot_path = os.path.join(output_dir, 'best_model_plots.png')
    fig_comp.savefig(best_plot_path)
    plt.close(fig_comp)
    print(f"Saved: {best_plot_path}")

def run_v1_reproduction(data_path='cleaned_weather.csv', epochs=50, batch_size=32, seed=42):
    """
    Exact reproduction of the original main.ipynb setup:
    1. Features: ['T', 'rh', 'p', 'wv', 'SWDR']
    2. Scaler fit on entire dataset (DATA LEAKAGE)
    3. 80/20 chronological sequence split (NO buffer gap)
    4. Model: LSTM(64) + Dropout(0.2) + Dense(32) + Dense(1)
    5. Fit: epochs=50, batch_size=32, validation_split=0.1, early stopping
    6. Evaluate on full test set (MAE, RMSE, R2, vs persistence)
    """
    from sklearn.preprocessing import MinMaxScaler
    tf.keras.utils.set_random_seed(seed)
    
    print("\n" + "=" * 78)
    print("RUNNING V1 REPRODUCTION (Original main.ipynb setup with Data Leakage)")
    print("=" * 78)
    
    df = pd.read_csv(data_path)
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)
    
    features = ['T', 'rh', 'p', 'wv', 'SWDR']
    df_feat = df[features].dropna()
    
    # LEAKAGE: Fit MinMaxScaler on entire dataset before splitting
    scaler_x = MinMaxScaler()
    scaler_y = MinMaxScaler()
    X_scaled = scaler_x.fit_transform(df_feat)
    y_scaled = scaler_y.fit_transform(df_feat[['T']])
    
    window_size = 144
    forecast_horizon = 144
    
    X, y, t_curr, y_true = [], [], [], []
    for i in range(len(X_scaled) - window_size - forecast_horizon + 1):
        X.append(X_scaled[i : i + window_size])
        y.append(y_scaled[i + window_size + forecast_horizon - 1])
        t_curr.append(df_feat['T'].iloc[i + window_size - 1])
        y_true.append(df_feat['T'].iloc[i + window_size + forecast_horizon - 1])
        
    X = np.array(X)
    y = np.array(y)
    t_curr = np.array(t_curr)
    y_true = np.array(y_true)
    
    # 80/20 chronological split (no gap)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    t_curr_test = t_curr[split_idx:]
    y_test_true = y_true[split_idx:]
    
    model = tf.keras.Sequential([
        tf.keras.layers.LSTM(64, return_sequences=False, input_shape=(window_size, len(features))),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(1)
    ], name="v1_reproduction_lstm")
    
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=3, restore_best_weights=True, verbose=1
    )
    
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        callbacks=[early_stopping],
        verbose=1
    )
    
    val_mae_scaled = min(history.history['val_mae'])
    val_mae_c = float(val_mae_scaled * (scaler_y.data_max_[0] - scaler_y.data_min_[0]))
    
    # Evaluate on test set
    preds_scaled = model.predict(X_test, batch_size=batch_size, verbose=0)
    preds = scaler_y.inverse_transform(preds_scaled).flatten()
    
    pers_mae = float(mean_absolute_error(y_test_true, t_curr_test))
    metrics = evaluate_metrics(y_test_true, preds, pers_mae=pers_mae)
    
    v1_result = {
        **metrics,
        'val_mae': round(val_mae_c, 4),
        'val_rmse': round(float(np.sqrt(min(history.history['val_loss']) * (scaler_y.data_max_[0] - scaler_y.data_min_[0])**2)), 4),
        'val_r2': None,
        'type': 'Legacy Baseline (Leakage)',
        'description': 'Original Notebook (80/20, full-fit scaler, batch 32, epochs 50, no gap)'
    }
    print(f"V1 Reproduction Results: Val MAE: {val_mae_c:.4f}°C, Test MAE: {metrics['mae']:.4f}°C, Test RMSE: {metrics['rmse']:.4f}°C, Test R²: {metrics['r2']:.4f}")
    return v1_result

def run_evaluation_suite(data_path='cleaned_weather.csv', epochs=10, batch_size=128, force_retrain=False, run_v1_repro=False):
    """
    Executes all baselines, models, target ablations, and feature ablations.
    Selects best model by validation MAE, evaluates on test set once,
    and produces all final results.
    """
    os.makedirs('results', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # 1. Load full 10min data and split
    df_10min, features_all = load_and_clean_data(data_path, resolution='10min', add_time_features=True)
    train_10min, val_10min, test_10min = split_data(df_10min, gap=288, verbose=True)
    
    # 2. Run Baselines
    print("\nEvaluating Baselines on Test Segment...")
    all_results, pers_mae, baseline_preds = run_baselines(train_10min, test_10min, seq_len=144, horizon=144)
    print(f"Persistence Test MAE: {pers_mae:.4f} °C")
    
    # 3. Define Experimental Configurations
    # Format: (display_name, model_type, resolution, target_mode, feature_mode, category)
    experiments = [
        ("LSTM (Notebook Reproduction)", "lstm", "10min", "absolute", "all", "Model Comparison"),
        ("Stacked LSTM (64->32)", "stacked_lstm", "10min", "absolute", "all", "Model Comparison"),
        ("GRU (64)", "gru", "10min", "absolute", "all", "Model Comparison"),
        ("Transformer Encoder", "transformer", "10min", "absolute", "all", "Model Comparison"),
        ("LSTM without Time Features", "lstm", "10min", "absolute", "no_time", "Feature Ablation"),
        ("LSTM with Residual Target", "lstm", "10min", "residual", "all", "Target Ablation"),
        ("Hourly LSTM (24h window)", "lstm", "hourly", "absolute", "all", "Resolution Comparison"),
    ]
    
    trained_models = {}
    best_val_mae = float('inf')
    best_model_name = None
    best_model_info = None
    
    for display_name, m_type, res, target_mode, feat_mode, category in experiments:
        save_path = f"models/model_{m_type}_{res}_{target_mode}_{feat_mode}.keras"
        meta_path = f"models/model_{m_type}_{res}_{target_mode}_{feat_mode}_meta.json"
        print("\n" + "=" * 78)
        print(f"RUNNING EXPERIMENT: {display_name}")
        print("=" * 78)
        
        args = argparse.Namespace(
            model=m_type,
            resolution=res,
            target=target_mode,
            features=feat_mode,
            epochs=epochs,
            batch_size=batch_size,
            lr=0.001,
            patience=3,
            seed=42,
            save_path=save_path,
            data_path=data_path
        )
        
        if (not force_retrain) and os.path.exists(save_path) and os.path.exists(meta_path):
            print(f"Loading existing trained model from {save_path}...")
            model = tf.keras.models.load_model(save_path)
            with open(meta_path, 'r') as f:
                meta = json.load(f)
        else:
            model, meta = train_model(args)
            
        trained_models[display_name] = {
            'model': model,
            'meta': meta,
            'save_path': save_path,
            'category': category,
            'resolution': res,
            'target': target_mode,
            'features': feat_mode
        }
        
        # Track best model strictly on validation MAE (10min resolution primary task)
        if res == '10min' and meta['val_mae'] < best_val_mae:
            best_val_mae = meta['val_mae']
            best_model_name = display_name
            best_model_info = trained_models[display_name]
            
    print("\n" + "=" * 78)
    print(f"BEST MODEL SELECTED BY VALIDATION MAE: {best_model_name} (Val MAE: {best_val_mae:.4f} °C)")
    print("=" * 78)
    
    # 4. Evaluate all trained models on Test Set (touching test set once)
    best_test_preds = None
    best_test_true = None
    best_test_timestamps = None
    
    for display_name, info in trained_models.items():
        res = info['resolution']
        target_mode = info['target']
        feat_mode = info['features']
        model = info['model']
        is_residual = (target_mode == 'residual')
        
        # Load appropriate resolution test data and scalers
        if res == 'hourly':
            df_curr, feat_cols = load_and_clean_data(data_path, resolution='hourly', add_time_features=(feat_mode == 'all'))
            train_curr, _, test_curr = split_data(df_curr, gap=48, verbose=False)
            seq_len, horizon = 24, 24
        else:
            df_curr, feat_cols = load_and_clean_data(data_path, resolution='10min', add_time_features=(feat_mode == 'all'))
            train_curr, _, test_curr = split_data(df_curr, gap=288, verbose=False)
            seq_len, horizon = 144, 144
            
        scaler_x, scaler_y = fit_scalers(train_curr, feat_cols, is_residual=is_residual, seq_len=seq_len, horizon=horizon)
        
        X_test, y_test_scaled, y_test_true, t_curr_test, timestamps = create_sliding_windows(
            test_curr, feat_cols, scaler_x, scaler_y, 
            seq_len=seq_len, horizon=horizon, is_residual=is_residual
        )
        
        pred_scaled = model.predict(X_test, batch_size=batch_size, verbose=0)
        if is_residual:
            pred_res = scaler_y.inverse_transform(pred_scaled).flatten()
            pred_abs = pred_res + t_curr_test
        else:
            pred_abs = scaler_y.inverse_transform(pred_scaled).flatten()
            
        # For hourly, compute persistence on hourly test set
        curr_pers_mae = pers_mae if res == '10min' else mean_absolute_error(y_test_true, t_curr_test)
        metrics = evaluate_metrics(y_test_true, pred_abs, pers_mae=curr_pers_mae)
        
        all_results[display_name] = {
            **metrics,
            'val_mae': round(info['meta']['val_mae'], 4),
            'val_rmse': round(info['meta']['val_rmse'], 4),
            'val_r2': round(info['meta']['val_r2'], 4),
            'type': info['category'],
            'description': f"{info['meta']['model']} ({res}, {target_mode}, {feat_mode})"
        }
        
        if display_name == best_model_name:
            best_test_preds = pred_abs
            best_test_true = y_test_true
            best_test_timestamps = timestamps
            
            # Save the best model assets as default weather_model.keras and scalers
            model.save('weather_model.keras')
            save_scalers(scaler_x, scaler_y, 'scaler_x.pkl', 'scaler_y.pkl')
            print(f"Saved primary production model '{display_name}' to 'weather_model.keras' with train-fit scalers.")
            
    # 5. Generate plots for the best model
    print("\nGenerating diagnostic plots for the best model...")
    generate_plots(best_test_true, best_test_preds, best_test_timestamps, best_model_name, output_dir='results')
    
    # 6. Optional Legacy V1 Reproduction Run
    if run_v1_repro:
        v1_res = run_v1_reproduction(data_path=data_path, epochs=50, batch_size=32)
        all_results["Original Notebook Setup (V1 Leaky Repro)"] = v1_res

    # 7. Save results/metrics.json and root metrics.json
    metrics_payload = {
        'best_model': best_model_name,
        'best_model_val_mae': round(best_val_mae, 4),
        'best_model_test_mae': all_results[best_model_name]['mae'],
        'best_model_test_rmse': all_results[best_model_name]['rmse'],
        'best_model_test_r2': all_results[best_model_name]['r2'],
        'persistence_test_mae': pers_mae,
        'all_results': all_results
    }
    
    with open('results/metrics.json', 'w') as f:
        json.dump(metrics_payload, f, indent=2)
    with open('metrics.json', 'w') as f:
        json.dump(metrics_payload, f, indent=2)
    print("Saved 'results/metrics.json' and 'metrics.json'.")
    
    # 8. Save results/metrics.csv
    csv_rows = []
    for name, res in all_results.items():
        cat = res.get('type', 'Model')
        v_mae = res.get('val_mae')
        v_mae_str = f"{v_mae:.4f}" if isinstance(v_mae, (int, float)) else "-"
        t_mae = f"{res['mae']:.4f}"
        t_rmse = f"{res['rmse']:.4f}"
        t_r2 = f"{res['r2']:.4f}"
        pct = res['pct_improvement']
        pct_str = f"{pct:+.2f}%" if pct != 0.0 else "0.00% (ref)"
        csv_rows.append({
            'Category': cat,
            'Model': name,
            'Val MAE (°C)': v_mae_str,
            'Test MAE (°C)': t_mae,
            'Test RMSE (°C)': t_rmse,
            'Test R²': t_r2,
            '% MAE gain vs persistence': pct_str
        })
    df_metrics = pd.DataFrame(csv_rows)
    df_metrics.to_csv('results/metrics.csv', index=False)
    print("Saved 'results/metrics.csv'.")

    # 9. Save config.json
    config_dict = {
        'RUN_V1_REPRO': run_v1_repro,
        'data_path': data_path,
        'resolution': '10min',
        'train_ratio': 0.70,
        'val_ratio': 0.15,
        'test_ratio': 0.15,
        'gap': 288,
        'seq_len': 144,
        'horizon': 144,
        'best_model': best_model_name,
        'features': ['T', 'rh', 'p', 'wv', 'SWDR', 'hour_sin', 'hour_cos']
    }
    with open('config.json', 'w') as f:
        json.dump(config_dict, f, indent=2)
    with open('results/config.json', 'w') as f:
        json.dump(config_dict, f, indent=2)
    print("Saved 'config.json'.")

    # 10. Generate results/metrics.md Markdown table
    md_lines = [
        "# Model Performance & Baseline Benchmark Results",
        "",
        "All metrics computed on the exact same unseen test segment (2020-11-11 to 2021-01-01, 7,042 windows at 10-minute resolution).",
        "Train/Val/Test split protocol: Chronological 70% / 15% / 15% with a 288-step (48-hour) leakage buffer.",
        "",
        "| Category | Model / Method | Val MAE (°C) | Test MAE (°C) | Test RMSE (°C) | Test R² | vs. Persistence MAE (%) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |"
    ]
    
    for name, res in all_results.items():
        cat = res.get('type', 'Model')
        v_mae = f"{res.get('val_mae', '-'):.4f}" if isinstance(res.get('val_mae'), (int, float)) else "-"
        t_mae = f"{res['mae']:.4f}"
        t_rmse = f"{res['rmse']:.4f}"
        t_r2 = f"{res['r2']:.4f}"
        imp = f"{res['pct_improvement']:+.2f}%" if res['pct_improvement'] != 0.0 else "0.00% (ref)"
        md_lines.append(f"| {cat} | **{name}** | {v_mae} | **{t_mae}** | {t_rmse} | {t_r2} | {imp} |")
        
    md_content = "\n".join(md_lines) + "\n"
    with open('results/metrics.md', 'w') as f:
        f.write(md_content)
    print("Saved 'results/metrics.md'.")
    
    print("\n" + "=" * 78)
    print("FINAL BENCHMARK TABLE:")
    print("=" * 78)
    print(md_content)
    
    return all_results

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate weather forecasting models and baselines.")
    parser.add_argument('--run_all', action='store_true', help='Run full end-to-end benchmark suite')
    parser.add_argument('--epochs', type=int, default=10, help='Max epochs per model in suite')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--force_retrain', action='store_true', help='Force retraining of models')
    parser.add_argument('--run_v1_repro', action='store_true', help='Execute legacy V1 reproduction model')
    args = parser.parse_args()
    
    run_evaluation_suite(
        epochs=args.epochs,
        batch_size=args.batch_size,
        force_retrain=args.force_retrain,
        run_v1_repro=args.run_v1_repro
    )
