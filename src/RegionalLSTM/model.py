"""Shared daily-to-fine-frequency LSTM for direct streamflow forecasts.

The daily encoder sees the older 27 days. Its hidden and cell states initialize
the fine-frequency encoder, which sees the most recent 72 hours. Both receive
the same basin-attribute embedding. No future meteorology enters this model.
"""

from __future__ import annotations

import torch
from torch import nn


class RegionalMultiFrequencyLSTM(nn.Module):
    """One parameter set shared by all upstream basins.

    The initialization is shared with the probabilistic model, which replaces
    the output layer with location, diagonal-scale and covariance-factor heads.
    Basin identity is represented by static attributes rather than an ID code.
    """

    def __init__(
        self,
        static_size: int,
        hidden_size: int = 64,
        static_embedding_size: int = 16,
        lead_hours: int = 48,
        feature_size: int = 5,
        num_layers: int = 1,
        dropout: float = 0.1,
        forecast_steps: int | None = None,
    ) -> None:
        super().__init__()
        # lead_hours remains an alias for callers of the original hourly model.
        output_steps = lead_hours if forecast_steps is None else forecast_steps
        if min(static_size, hidden_size, static_embedding_size, output_steps, num_layers) < 1:
            raise ValueError("Model dimensions must be positive.")
        self.forecast_steps = output_steps
        self.lead_hours = output_steps
        self.num_layers = num_layers
        self.static_embedding = nn.Sequential(
            nn.Linear(static_size, static_embedding_size), nn.Tanh()
        )
        recurrent_dropout = dropout if num_layers > 1 else 0.0
        self.daily_lstm = nn.LSTM(
            feature_size + static_embedding_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=recurrent_dropout,
        )
        self.hidden_transfer = nn.Linear(hidden_size, hidden_size)
        self.cell_transfer = nn.Linear(hidden_size, hidden_size)
        self.hourly_lstm = nn.LSTM(
            feature_size + static_embedding_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=recurrent_dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size + static_embedding_size + 1, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_steps),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
