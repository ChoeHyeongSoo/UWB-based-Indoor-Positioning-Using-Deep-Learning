"""Feature scaling and windowing shared by training and inference."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Standardizer:
    """Per-column ``(x - mean) / scale``; stored inside the model bundle."""

    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, data: np.ndarray) -> "Standardizer":
        data = np.asarray(data, dtype=float)
        scale = data.std(axis=0)
        scale[scale == 0] = 1.0
        return cls(data.mean(axis=0), scale)

    def transform(self, data: np.ndarray) -> np.ndarray:
        return (np.asarray(data, dtype=float) - self.mean) / self.scale

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        return np.asarray(data, dtype=float) * self.scale + self.mean

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Standardizer":
        return cls(np.array(d["mean"], dtype=float), np.array(d["scale"], dtype=float))


def make_windows(x: np.ndarray, seq_length: int) -> np.ndarray:
    """Sliding windows over consecutive rows.

    Window ``i`` covers rows ``i .. i + seq_length - 1``; its target is the last
    row, so the result has ``len(x) - seq_length + 1`` windows.
    """
    x = np.asarray(x)
    if len(x) < seq_length:
        return np.empty((0, seq_length, x.shape[1]), dtype=x.dtype)
    return np.lib.stride_tricks.sliding_window_view(x, seq_length, axis=0).transpose(0, 2, 1)
