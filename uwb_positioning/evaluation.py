"""Compare positioning methods on the held-out part of a labelled session."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .geometry import path_error
from .inference import Predictor
from .trilateration import trilaterate_2d


def predict_all(df: pd.DataFrame, predictors: dict[str, Predictor]) -> dict[str, np.ndarray]:
    """Coordinates from every method for every row of ``df`` (time order)."""
    d = df[list(config.DISTANCE_COLUMNS)].to_numpy(dtype=float)
    out = {
        "module": df[["est_x", "est_y"]].to_numpy(dtype=float),
        "trilateration": trilaterate_2d(d, config.ANCHOR_XY),
    }
    for name, predictor in predictors.items():
        out[name] = predictor.predict(d)
    return out


def summarize(errors: np.ndarray) -> dict[str, float]:
    e = errors[~np.isnan(errors)]
    return {
        "n": int(len(e)),
        "mean_m": float(e.mean()),
        "rmse_m": float(np.sqrt((e**2).mean())),
        "mse_m2": float((e**2).mean()),
        "p95_m": float(np.percentile(e, 95)),
    }


def evaluate(df: pd.DataFrame, predictors: dict[str, Predictor], test_start: int,
             path_vertices: np.ndarray = config.PATH_VERTICES) -> pd.DataFrame:
    """Path error per method on rows ``test_start:`` — all rows and outlier-free rows."""
    preds = predict_all(df, predictors)
    clean = ~df["is_outlier"].to_numpy(dtype=bool)[test_start:]
    label = df[list(config.GT_COLUMNS)].to_numpy(dtype=float)[test_start:]
    rows = []
    for name, xy in preds.items():
        xy = xy[test_start:]
        err = np.full(len(xy), np.nan)
        valid = ~np.isnan(xy).any(axis=1)
        err[valid] = path_error(xy[valid], path_vertices)
        # Distance to the label also counts error along the path. The label is
        # derived from the module estimate, so this is not an independent reference.
        to_label = np.linalg.norm(xy - label, axis=1)
        for subset, sel in (("all", slice(None)), ("no_outliers", clean)):
            rows.append({"method": name, "subset": subset, **summarize(err[sel]),
                         "label_mean_m": float(np.nanmean(to_label[sel]))})
    return pd.DataFrame(rows)
