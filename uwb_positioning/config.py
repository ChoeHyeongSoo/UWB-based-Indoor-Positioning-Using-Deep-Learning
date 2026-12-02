"""Site configuration: anchor layout, reference path and runtime defaults.

Everything that describes the physical test site lives here so that the
serial parser, the training code and the real-time script agree on it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Anchor:
    id: str  # DWM-1000 node id as printed on the serial line
    x: float
    y: float
    z: float


# The order of this tuple IS the feature column order of every model.
# It matches the column order of the recorded data set
# ((0,0), (0,6.48), (4,0), (4,6.48)).
ANCHORS: tuple[Anchor, ...] = (
    Anchor("116D", 0.00, 0.00, 2.02),
    Anchor("C4A7", 0.00, 6.48, 2.02),
    Anchor("1104", 4.00, 0.00, 2.02),
    Anchor("1374", 4.00, 6.48, 2.02),
)

ANCHOR_IDS: tuple[str, ...] = tuple(a.id for a in ANCHORS)
ANCHOR_XY: np.ndarray = np.array([[a.x, a.y] for a in ANCHORS], dtype=float)

# Rectangle the tag was carried along while recording (metres, closed loop).
PATH_VERTICES: np.ndarray = np.array(
    [
        [0.9663, 4.62724],
        [0.9663, 1.61536],
        [3.0635, 1.61536],
        [3.0635, 4.62724],
    ],
    dtype=float,
)

DISTANCE_COLUMNS: tuple[str, ...] = tuple(f"d_{i}" for i in ANCHOR_IDS)
EST_COLUMNS: tuple[str, ...] = ("est_x", "est_y", "est_z")
GT_COLUMNS: tuple[str, ...] = ("gt_x", "gt_y")

SEQ_LENGTH = 10  # LSTM window (samples)
SERIAL_PORT = "COM4"
SERIAL_BAUD = 115200
SEED = 777

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "hw" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "hw" / "processed"
ARTIFACT_DIR = REPO_ROOT / "artifacts"
