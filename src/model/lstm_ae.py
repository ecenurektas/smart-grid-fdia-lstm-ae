"""PyTorch LSTM-Autoencoder for multivariate smart grid time-series anomaly detection."""

from __future__ import annotations

import torch
import torch.nn as nn


class LSTMAutoencoder(nn.Module):
    """Sequence-to-sequence LSTM Autoencoder.

    Architecture:
        Input (B, T, F)
          -> Encoder LSTM (num_layers, hidden_dim)
          -> Final hidden state -> Linear -> Latent (B, latent_dim)
          -> RepeatVector (B, T, latent_dim)
          -> Decoder LSTM (num_layers, hidden_dim)
          -> Linear projection -> Reconstructed sequence (B, T, F)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        latent_dim: int = 16,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.dropout = dropout

        lstm_dropout = dropout if num_layers > 1 else 0.0

        self.encoder_lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.to_latent = nn.Linear(hidden_dim, latent_dim)

        self.decoder_lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.output_layer = nn.Linear(hidden_dim, input_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input sequence (B, T, F) into latent vector (B, latent_dim)."""
        _, (h_n, _) = self.encoder_lstm(x)
        # h_n has shape (num_layers, B, hidden_dim); take top layer hidden state
        return self.to_latent(h_n[-1])

    def decode(self, z: torch.Tensor, seq_len: int) -> torch.Tensor:
        """Decode latent vector (B, latent_dim) into reconstructed sequence (B, T, F)."""
        repeated = z.unsqueeze(1).repeat(1, seq_len, 1)
        decoded, _ = self.decoder_lstm(repeated)
        return self.output_layer(decoded)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct input sequence (B, T, F)."""
        seq_len = x.size(1)
        z = self.encode(x)
        return self.decode(z, seq_len)
