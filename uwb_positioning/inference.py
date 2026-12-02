"""Model bundles and the single inference path used offline and in real time.

A bundle holds everything needed to turn ranges into coordinates: weights,
architecture, both scalers, window length and the anchor column order.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from . import config
from .features import Standardizer, make_windows
from .models import build_model

BUNDLE_VERSION = 1


def save_bundle(path: str | Path, model: torch.nn.Module, kind: str, model_kwargs: dict,
                x_scaler: Standardizer, y_scaler: Standardizer, seq_length: int,
                anchor_ids: Sequence[str] = config.ANCHOR_IDS, meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": BUNDLE_VERSION,
            "kind": kind,
            "model_kwargs": dict(model_kwargs),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "x_scaler": x_scaler.to_dict(),
            "y_scaler": y_scaler.to_dict(),
            "seq_length": int(seq_length),
            "anchor_ids": list(anchor_ids),
            "meta": meta or {},
        },
        path,
    )


class Predictor:
    """Ranges (metres, anchor column order) -> coordinates (metres)."""

    def __init__(self, bundle: dict):
        if bundle.get("version") != BUNDLE_VERSION:
            raise ValueError(f"unsupported bundle version {bundle.get('version')!r}")
        self.kind: str = bundle["kind"]
        self.anchor_ids: tuple[str, ...] = tuple(bundle["anchor_ids"])
        self.seq_length: int = bundle["seq_length"] if self.kind == "lstm" else 1
        self.x_scaler = Standardizer.from_dict(bundle["x_scaler"])
        self.y_scaler = Standardizer.from_dict(bundle["y_scaler"])
        self.meta: dict = bundle.get("meta", {})
        self.model = build_model(self.kind, **bundle["model_kwargs"])
        self.model.load_state_dict(bundle["state_dict"])
        self.model.eval()

    @classmethod
    def load(cls, path: str | Path) -> "Predictor":
        return cls(torch.load(path, map_location="cpu", weights_only=True))

    def _forward(self, scaled: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            out = self.model(torch.as_tensor(scaled, dtype=torch.float32))
        return self.y_scaler.inverse_transform(out.numpy())

    def predict(self, distances: np.ndarray) -> np.ndarray:
        """Predict for a time-ordered block of samples, shape ``(n, n_anchors)``.

        Returns ``(n, 2)``. For the LSTM the first ``seq_length - 1`` rows are
        NaN because their window is incomplete.
        """
        scaled = self.x_scaler.transform(np.atleast_2d(distances))
        if self.kind != "lstm":
            return self._forward(scaled)
        out = np.full((len(scaled), 2), np.nan)
        windows = make_windows(scaled, self.seq_length)
        if len(windows):
            out[self.seq_length - 1:] = self._forward(np.ascontiguousarray(windows))
        return out

    def stream(self) -> "StreamPredictor":
        return StreamPredictor(self)


class StreamPredictor:
    """Feed samples one at a time; returns a coordinate once the window is full."""

    def __init__(self, predictor: Predictor):
        self._p = predictor
        self._buffer: deque[np.ndarray] = deque(maxlen=predictor.seq_length)

    def push(self, distances: np.ndarray) -> np.ndarray | None:
        scaled = self._p.x_scaler.transform(np.asarray(distances, dtype=float).reshape(1, -1))[0]
        if self._p.kind != "lstm":
            return self._p._forward(scaled[None, :])[0]
        self._buffer.append(scaled)
        if len(self._buffer) < self._p.seq_length:
            return None
        return self._p._forward(np.stack(self._buffer)[None, :, :])[0]
