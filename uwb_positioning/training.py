"""Training on a labelled session with a chronological hold-out."""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from . import config
from .features import Standardizer, make_windows
from .models import build_model

DEFAULT_MODEL_KWARGS = {
    "dnn": {"input_size": len(config.ANCHORS), "hidden_size": 128, "output_size": 2},
    "lstm": {"input_size": len(config.ANCHORS), "hidden_size": 128, "output_size": 2,
             "dropout_prob": 0.5},
}


def holdout_start(n_rows: int, test_fraction: float = 0.2) -> int:
    """First row of the hold-out: the recording is a time series, so the last
    ``test_fraction`` of it is held out instead of a random sample."""
    return int(round(n_rows * (1.0 - test_fraction)))


@dataclass
class TrainResult:
    model: nn.Module
    kind: str
    model_kwargs: dict
    x_scaler: Standardizer
    y_scaler: Standardizer
    seq_length: int
    history: list[dict]
    meta: dict


def _examples(kind: str, x: np.ndarray, y: np.ndarray, keep: np.ndarray, seq_length: int):
    """Inputs/targets for rows flagged in ``keep``. LSTM windows run over the
    unfiltered stream, exactly as the real-time buffer sees it."""
    if kind == "lstm":
        last = np.arange(seq_length - 1, len(x))
        sel = keep[last]
        return np.ascontiguousarray(make_windows(x, seq_length)[sel]), y[last][sel]
    return x[keep], y[keep]


def train_model(df: pd.DataFrame, kind: str, *, epochs: int = 200, patience: int = 20,
                batch_size: int = 64, lr: float = 1e-3, test_fraction: float = 0.2,
                val_fraction: float = 0.1, seq_length: int = config.SEQ_LENGTH,
                seed: int = config.SEED, model_kwargs: dict | None = None,
                verbose: bool = True) -> TrainResult:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model_kwargs = {**DEFAULT_MODEL_KWARGS[kind], **(model_kwargs or {})}
    x_all = df[list(config.DISTANCE_COLUMNS)].to_numpy(dtype=float)
    y_all = df[list(config.GT_COLUMNS)].to_numpy(dtype=float)
    clean = ~df["is_outlier"].to_numpy(dtype=bool)

    test_start = holdout_start(len(df), test_fraction)
    val_start = int(round(test_start * (1.0 - val_fraction)))
    fit_rows = slice(0, val_start)
    val_rows = slice(val_start, test_start)

    x_scaler = Standardizer.fit(x_all[fit_rows][clean[fit_rows]])
    y_scaler = Standardizer.fit(y_all[fit_rows][clean[fit_rows]])
    xs, ys = x_scaler.transform(x_all), y_scaler.transform(y_all)

    x_fit, y_fit = _examples(kind, xs[fit_rows], ys[fit_rows], clean[fit_rows], seq_length)
    x_val, y_val = _examples(kind, xs[val_rows], ys[val_rows], clean[val_rows], seq_length)
    to_t = lambda a: torch.as_tensor(a, dtype=torch.float32)  # noqa: E731
    loader = DataLoader(TensorDataset(to_t(x_fit), to_t(y_fit)), batch_size=batch_size,
                        shuffle=True, generator=torch.Generator().manual_seed(seed))
    x_val_t, y_val_t = to_t(x_val), to_t(y_val)

    model = build_model(kind, **model_kwargs)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history: list[dict] = []
    best_val, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(x_val_t), y_val_t).item()
        history.append({"epoch": epoch, "train_loss": total / len(x_fit), "val_loss": val_loss})
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        if verbose and (epoch == 1 or epoch % 10 == 0):
            print(f"[{kind}] epoch {epoch:4d}  train {history[-1]['train_loss']:.5f}  val {val_loss:.5f}")
        if epoch - best_epoch >= patience:
            if verbose:
                print(f"[{kind}] early stop at epoch {epoch} (best {best_epoch}, val {best_val:.5f})")
            break

    model.load_state_dict(best_state)
    model.eval()
    meta = {
        "n_rows": len(df), "test_start": test_start, "val_start": val_start,
        "n_fit_examples": len(x_fit), "n_val_examples": len(x_val),
        "best_epoch": best_epoch, "best_val_loss": best_val, "seed": seed,
        "test_fraction": test_fraction,
    }
    return TrainResult(model, kind, model_kwargs, x_scaler, y_scaler, seq_length, history, meta)
