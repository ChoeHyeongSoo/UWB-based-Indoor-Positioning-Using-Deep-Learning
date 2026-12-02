"""Regression models: ranges to the anchors -> tag (x, y)."""
from __future__ import annotations

import torch
import torch.nn as nn


class DNN(nn.Module):
    """One hidden layer MLP. Input ``(batch, n_anchors)``."""

    def __init__(self, input_size: int = 4, hidden_size: int = 128, output_size: int = 2):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.relu(self.fc1(x)))


class LSTMModel(nn.Module):
    """Two stacked LSTM layers with dropout. Input ``(batch, seq, n_anchors)``."""

    def __init__(self, input_size: int = 4, hidden_size: int = 128, output_size: int = 2,
                 dropout_prob: float = 0.5):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.dropout1 = nn.Dropout(dropout_prob)
        self.lstm2 = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.dropout2 = nn.Dropout(dropout_prob)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm1(x)
        out = self.dropout1(out)
        out, _ = self.lstm2(out)
        out = self.dropout2(out)
        return self.fc(out[:, -1, :])


MODEL_KINDS = {"dnn": DNN, "lstm": LSTMModel}


def build_model(kind: str, **kwargs) -> nn.Module:
    try:
        return MODEL_KINDS[kind](**kwargs)
    except KeyError:
        raise ValueError(f"unknown model kind {kind!r}; expected one of {sorted(MODEL_KINDS)}") from None
