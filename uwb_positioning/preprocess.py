"""Turn a raw recording into a labelled data set.

Python port of ``legacy/UWB_Positioning/HW/data/{clustering,filter_label,ground}.m``.

There is no independent position reference for the recording, so the label is
the module's own estimate snapped onto the rectangle the tag was carried along,
and samples whose estimate is far from its neighbours are flagged as outliers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from . import config
from .geometry import project_to_path


def detect_outliers(est_xy: np.ndarray, n_clusters: int = 40, n_std: float = 2.0,
                    seed: int = config.SEED) -> np.ndarray:
    """Flag estimates farther than ``mean + n_std * std`` from their k-means centre.

    Returns a boolean array, ``True`` for outliers.
    """
    est_xy = np.asarray(est_xy, dtype=float)
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(est_xy)
    dist = np.linalg.norm(est_xy - km.cluster_centers_[km.labels_], axis=1)
    outlier = np.zeros(len(est_xy), dtype=bool)
    for k in range(n_clusters):
        members = km.labels_ == k
        d = dist[members]
        std = d.std(ddof=1) if len(d) > 1 else 0.0  # MATLAB std() normalises by n-1
        outlier[members] = ~(d < d.mean() + n_std * std)
    return outlier


def label_session(raw: pd.DataFrame, path_vertices: np.ndarray = config.PATH_VERTICES,
                  **outlier_kwargs) -> pd.DataFrame:
    """Add ``gt_x``, ``gt_y`` and ``is_outlier`` to a raw session frame (row order kept)."""
    required = [*config.DISTANCE_COLUMNS, "est_x", "est_y"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"raw session is missing columns: {missing}")

    out = raw.dropna(subset=required).reset_index(drop=True).copy()
    est_xy = out[["est_x", "est_y"]].to_numpy(dtype=float)
    gt, _ = project_to_path(est_xy, path_vertices)
    out["gt_x"], out["gt_y"] = gt[:, 0], gt[:, 1]
    out["is_outlier"] = detect_outliers(est_xy, **outlier_kwargs)
    return out
