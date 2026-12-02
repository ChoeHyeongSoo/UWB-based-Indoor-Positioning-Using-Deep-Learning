"""Linear least-squares trilateration baseline."""
from __future__ import annotations

import numpy as np


def trilaterate_2d(distances: np.ndarray, anchors_xy: np.ndarray) -> np.ndarray:
    """Estimate (x, y) from ranges to three or more anchors.

    Subtracting the first range equation from the others removes the quadratic
    terms.  When all anchors are mounted at the same height the unknown tag
    height cancels as well, so slant ranges can be used directly.
    """
    d = np.atleast_2d(np.asarray(distances, dtype=float))
    a = np.asarray(anchors_xy, dtype=float)
    if a.shape[0] < 3 or d.shape[1] != a.shape[0]:
        raise ValueError("need one range per anchor and at least three anchors")

    A = 2.0 * (a[1:] - a[0])  # (m-1, 2)
    k = np.sum(a**2, axis=1)
    b = (d[:, :1] ** 2 - d[:, 1:] ** 2) + (k[1:] - k[0])  # (n, m-1)
    return b @ np.linalg.pinv(A).T
