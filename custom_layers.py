"""
custom_layers.py
Reusable, serializable custom Keras layers for time-series forecasting.
Decorated with @tf.keras.utils.register_keras_serializable for seamless model saving and loading.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer, MultiHeadAttention, LayerNormalization, Dense, Dropout

@tf.keras.utils.register_keras_serializable(package="custom_layers")
class PositionalEncoding(Layer):
    """
    Computes fixed sinusoidal positional encodings for sequence inputs.
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    def __init__(self, seq_len=144, d_model=64, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model
        
        # Precompute positional encoding matrix
        pe = np.zeros((seq_len, d_model), dtype=np.float32)
        position = np.arange(0, seq_len, dtype=np.float32)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2, dtype=np.float32) * -(np.log(10000.0) / d_model))
        
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        self.pe = tf.constant(pe[np.newaxis, :, :], dtype=tf.float32)

    def call(self, inputs):
        # inputs shape: (batch_size, seq_len, d_model)
        return inputs + self.pe[:, :tf.shape(inputs)[1], :]

    def get_config(self):
        config = super().get_config()
        config.update({
            "seq_len": self.seq_len,
            "d_model": self.d_model,
        })
        return config

@tf.keras.utils.register_keras_serializable(package="custom_layers")
class TransformerEncoderBlock(Layer):
    """
    A single Transformer Encoder block comprising:
    - Multi-Head Self-Attention with residual connection & LayerNorm
    - Feed-Forward Network with residual connection & LayerNorm
    """
    def __init__(self, d_model=64, num_heads=4, ff_dim=128, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate
        
        self.attention = MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads,
            dropout=dropout_rate
        )
        self.norm1 = LayerNormalization(epsilon=1e-6)
        self.norm2 = LayerNormalization(epsilon=1e-6)
        self.ffn_dense1 = Dense(ff_dim, activation="relu")
        self.ffn_dense2 = Dense(d_model)
        self.dropout = Dropout(dropout_rate)

    def call(self, inputs, training=False):
        attn_out = self.attention(inputs, inputs, training=training)
        attn_out = self.dropout(attn_out, training=training)
        x1 = self.norm1(inputs + attn_out)
        
        ffn_out = self.ffn_dense1(x1)
        ffn_out = self.ffn_dense2(ffn_out)
        ffn_out = self.dropout(ffn_out, training=training)
        return self.norm2(x1 + ffn_out)

    def get_config(self):
        config = super().get_config()
        config.update({
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "dropout_rate": self.dropout_rate,
        })
        return config
