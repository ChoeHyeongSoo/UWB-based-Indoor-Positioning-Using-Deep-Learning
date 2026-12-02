"""Geometry helpers for the closed reference path."""
from __future__ import annotations

import numpy as np


def project_to_path(points: np.ndarray, vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project points onto the closed polygon ``vertices``.

    Returns ``(nearest_points, distances)`` with shapes ``(n, 2)`` and ``(n,)``.
    Ties between sides resolve to the first side, as in the original MATLAB code.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    starts = np.asarray(vertices, dtype=float)
    ends = np.roll(starts, -1, axis=0)
    seg = ends - starts  # (s, 2)
    seg_len2 = np.einsum("ij,ij->i", seg, seg)
    if np.any(seg_len2 == 0):
        raise ValueError("path contains a zero-length side")

    rel = points[:, None, :] - starts[None, :, :]  # (n, s, 2)
    t = np.clip(np.einsum("nsj,sj->ns", rel, seg) / seg_len2, 0.0, 1.0)
    candidates = starts[None, :, :] + t[:, :, None] * seg[None, :, :]
    dists = np.linalg.norm(points[:, None, :] - candidates, axis=2)  # (n, s)
    best = np.argmin(dists, axis=1)
    rows = np.arange(len(points))
    return candidates[rows, best], dists[rows, best]


def path_error(points: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    """Shortest distance from each point to the reference path (cross-track error)."""
    return project_to_path(points, vertices)[1]
