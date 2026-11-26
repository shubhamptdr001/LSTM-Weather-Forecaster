"""
train.py
Model training CLI supporting multiple architectures:
1) lstm (reproduction of main.ipynb: single LSTM 64 + Dropout 0.2 + Dense 32 + Dense 1)
2) stacked_lstm (LSTM 64 -> LSTM 32 with dropout)
3) gru (GRU 64 + Dropout 0.2 + Dense 32 + Dense 1)
4) transformer (2-layer, 4-head Transformer encoder, d_model 64)

Features:
- Absolute vs Residual target training
- Time features ablation (all vs no_time)
- Resolution options: 10min (144-step window) vs hourly (24-step window)
- Early stopping on validation loss, fixed random seeds, CPU-optimized batching
"""

import os
import argparse
import json
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Input, Dense, Dropout, LSTM, GRU, 
    MultiHeadAttention, LayerNormalization, GlobalAveragePooling1D
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocess import (
    load_and_clean_data, split_data, fit_scalers, 
    save_scalers, create_sliding_windows
)

def set_seed(seed=42):
    """Sets random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

def build_reproduction_lstm(input_shape):
    """(1) Exact reproduction of main.ipynb architecture: LSTM(64) + Dropout(0.2) + Dense(32) + Dense(1)."""
    model = Sequential([
        Input(shape=input_shape),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1)
    ], name="reproduction_lstm")
    return model

def build_stacked_lstm(input_shape):
    """(2) Stacked LSTM architecture: LSTM(64) -> Dropout(0.2) -> LSTM(32) -> Dropout(0.2) -> Dense(1)."""
    model = Sequential([
        Input(shape=input_shape),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(1)
    ], name="stacked_lstm")
    return model

def build_gru(input_shape):
    """(3) Gated Recurrent Unit: GRU(64) + Dropout(0.2) + Dense(32) + Dense(1)."""
    model = Sequential([
        Input(shape=input_shape),
        GRU(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1)
    ], name="gru_forecaster")
    return model

def build_transformer(input_shape, d_model=64, num_heads=4, ff_dim=128):
    """(4) Small Transformer encoder: 2 layers, 4 heads, d_model 64."""
    inputs = Input(shape=input_shape)
    x = Dense(d_model)(inputs)
    
    for _ in range(2):
        attn_out = MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads, dropout=0.1)(x, x)
        x = LayerNormalization(epsilon=1e-6)(x + attn_out)
        ffn_out = Dense(ff_dim, activation='relu')(x)
        ffn_out = Dense(d_model)(ffn_out)
        x = LayerNormalization(epsilon=1e-6)(x + ffn_out)
        
    x = GlobalAveragePooling1D()(x)
    x = Dropout(0.2)(x)
    x = Dense(32, activation='relu')(x)
    outputs = Dense(1)(x)
    
    model = Model(inputs=inputs, outputs=outputs, name="transformer_encoder")
    return model

def get_model(model_name, input_shape):
    """Factory function for model builders."""
    builders = {
        'lstm': build_reproduction_lstm,
        'stacked_lstm': build_stacked_lstm,
        'gru': build_gru,
        'transformer': build_transformer
    }
    if model_name not in builders:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {list(builders.keys())}")
    return builders[model_name](input_shape)

def train_model(args):
    """Executes model training pipeline with validation monitoring."""
    set_seed(args.seed)
    
    print("\n" + "=" * 78)
    print(f"TRAINING SETUP:")
    print(f"  Model Architecture : {args.model}")
    print(f"  Temporal Resolution: {args.resolution}")
    print(f"  Target Mode        : {args.target}")
    print(f"  Time Features      : {args.features}")
    print(f"  Batch Size / Epochs: {args.batch_size} / {args.epochs} (Patience={args.patience})")
    print("=" * 78)
    
    add_time = (args.features == 'all')
    is_residual = (args.target == 'residual')
    
    gap = 288 if args.resolution == '10min' else 48
    seq_len = 144 if args.resolution == '10min' else 24
    horizon = 144 if args.resolution == '10min' else 24
    
    # 1. Load data
    df, feature_cols = load_and_clean_data(
        file_path=args.data_path, 
        resolution=args.resolution, 
        add_time_features=add_time
    )
    
    # 2. Split data (70/15/15 chronological with buffer gaps)
    train_df, val_df, _ = split_data(df, train_ratio=0.70, val_ratio=0.15, gap=gap, verbose=True)
    
    # 3. Fit scalers on train_df ONLY
    scaler_x, scaler_y = fit_scalers(
        train_df, feature_cols, 
        is_residual=is_residual, 
        seq_len=seq_len, horizon=horizon
    )
    
    # Save scalers for application/evaluation inference
    os.makedirs(os.path.dirname(args.save_path) if os.path.dirname(args.save_path) else '.', exist_ok=True)
    save_scalers(scaler_x, scaler_y, 'scaler_x.pkl', 'scaler_y.pkl')
    
    # 4. Generate sequences
    X_train, y_train, y_train_true, t_curr_train, _ = create_sliding_windows(
        train_df, feature_cols, scaler_x, scaler_y, 
        seq_len=seq_len, horizon=horizon, is_residual=is_residual
    )
    X_val, y_val, y_val_true, t_curr_val, _ = create_sliding_windows(
        val_df, feature_cols, scaler_x, scaler_y, 
        seq_len=seq_len, horizon=horizon, is_residual=is_residual
    )
    
    print(f"Sequence dimensions: X_train={X_train.shape}, X_val={X_val.shape}")
    
    # 5. Build and compile model
    model = get_model(args.model, input_shape=(X_train.shape[1], X_train.shape[2]))
    optimizer = tf.keras.optimizers.Adam(learning_rate=args.lr)
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
    model.summary()
    
    callbacks = [
        EarlyStopping(
            monitor='val_loss', 
            patience=args.patience, 
            restore_best_weights=True, 
            verbose=1
        )
    ]
    
    # 6. Fit model
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    # 7. Evaluate on validation set
    y_val_pred_scaled = model.predict(X_val)
    if is_residual:
        val_pred_res = scaler_y.inverse_transform(y_val_pred_scaled).flatten()
        val_pred_abs = val_pred_res + t_curr_val
    else:
        val_pred_abs = scaler_y.inverse_transform(y_val_pred_scaled).flatten()
        
    val_mae = mean_absolute_error(y_val_true, val_pred_abs)
    val_rmse = float(np.sqrt(mean_squared_error(y_val_true, val_pred_abs)))
    val_r2 = r2_score(y_val_true, val_pred_abs)
    
    # Persistence on validation set
    pers_val_mae = mean_absolute_error(y_val_true, t_curr_val)
    pers_val_rmse = float(np.sqrt(mean_squared_error(y_val_true, t_curr_val)))
    pers_val_r2 = r2_score(y_val_true, t_curr_val)
    
    print("\n" + "=" * 78)
    print("VALIDATION SET RESULTS (Used for Model Selection):")
    print(f"  Model Val MAE : {val_mae:.4f} C (RMSE: {val_rmse:.4f} C, R2: {val_r2:.4f})")
    print(f"  Persist Val   : {pers_val_mae:.4f} C (RMSE: {pers_val_rmse:.4f} C, R2: {pers_val_r2:.4f})")
    val_improvement = ((pers_val_mae - val_mae) / pers_val_mae) * 100.0
    print(f"  Validation MAE Improvement over Persistence: {val_improvement:+.2f}%")
    print("=" * 78)
    
    # 8. Save model
    model.save(args.save_path)
    print(f"Model saved to '{args.save_path}'.")
    
    # Save training metadata
    meta = {
        'model': args.model,
        'resolution': args.resolution,
        'target': args.target,
        'features': args.features,
        'feature_cols': feature_cols,
        'seq_len': seq_len,
        'horizon': horizon,
        'val_mae': float(val_mae),
        'val_rmse': float(val_rmse),
        'val_r2': float(val_r2),
        'pers_val_mae': float(pers_val_mae),
        'history': {
            'loss': [float(x) for x in history.history['loss']],
            'val_loss': [float(x) for x in history.history['val_loss']],
            'mae': [float(x) for x in history.history['mae']],
            'val_mae': [float(x) for x in history.history['val_mae']],
        }
    }
    
    meta_path = args.save_path.replace('.keras', '_meta.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"Metadata saved to '{meta_path}'.")
    
    return model, meta

def main():
    parser = argparse.ArgumentParser(description="Train weather temperature forecasting models.")
    parser.add_argument('--model', type=str, choices=['lstm', 'stacked_lstm', 'gru', 'transformer'], default='lstm')
    parser.add_argument('--resolution', type=str, choices=['10min', 'hourly'], default='10min')
    parser.add_argument('--target', type=str, choices=['absolute', 'residual'], default='absolute')
    parser.add_argument('--features', type=str, choices=['all', 'no_time'], default='all')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--patience', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_path', type=str, default='weather_model.keras')
    parser.add_argument('--data_path', type=str, default='cleaned_weather.csv')
    args = parser.parse_args()
    
    train_model(args)

if __name__ == '__main__':
    main()
