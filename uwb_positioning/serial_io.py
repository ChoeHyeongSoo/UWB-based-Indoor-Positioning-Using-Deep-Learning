"""Reading range measurements from the DWM-1001 tag (or from a recording).

The tag prints one line per measurement, for example::

    116D[0.00,0.00,2.02]=4.83 C4A7[0.00,6.48,2.02]=2.00 1104[4.00,0.00,2.02]=5.77 1374[4.00,6.48,2.02]=3.81 est[0.73,4.72,1.33,57]

``<anchor id>[<anchor position>]=<range in metres>`` per anchor, followed by
the position the module estimated itself.
"""
from __future__ import annotations

import csv
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from . import config

_RANGE_RE = re.compile(r"\b([0-9A-Fa-f]{4})\[[^\]]*\]=([-+]?\d*\.?\d+)")
_EST_RE = re.compile(r"\best\[?([^\]\r\n]*)\]?")


@dataclass(frozen=True)
class Sample:
    distances: dict[str, float]  # anchor id -> range (m)
    est: tuple[float, ...] | None = None  # module's own estimate (x, y, z, ...)

    def features(self, anchor_ids: Sequence[str] = config.ANCHOR_IDS) -> np.ndarray | None:
        """Ranges in model column order, or ``None`` if an anchor is missing."""
        try:
            return np.array([self.distances[a] for a in anchor_ids], dtype=float)
        except KeyError:
            return None


def parse_line(line: str) -> Sample | None:
    """Parse one serial line. Returns ``None`` when it carries no range."""
    distances = {m.group(1).upper(): float(m.group(2)) for m in _RANGE_RE.finditer(line)}
    if not distances:
        return None
    est = None
    m = _EST_RE.search(line)
    if m:
        try:
            est = tuple(float(v) for v in m.group(1).split(",") if v.strip())
        except ValueError:
            est = None
    return Sample(distances, est or None)


def serial_samples(port: str = config.SERIAL_PORT, baud: int = config.SERIAL_BAUD) -> Iterator[Sample]:
    """Yield samples from the tag until the port is closed."""
    import serial  # pyserial; imported lazily so replay works without it

    with serial.Serial(port, baud, timeout=1) as ser:
        while True:
            raw = ser.readline()
            if not raw:
                continue
            sample = parse_line(raw.decode("utf-8", errors="ignore"))
            if sample is not None:
                yield sample


def replay_samples(csv_path: str | Path, interval: float = 0.0) -> Iterator[Sample]:
    """Yield samples from a recorded session CSV, optionally paced by ``interval`` seconds."""
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            distances = {
                a: float(row[c])
                for a, c in zip(config.ANCHOR_IDS, config.DISTANCE_COLUMNS)
                if row.get(c) not in (None, "")
            }
            est = tuple(float(row[c]) for c in config.EST_COLUMNS if row.get(c) not in (None, ""))
            yield Sample(distances, est or None)
            if interval > 0:
                time.sleep(interval)


class SessionWriter:
    """Append samples to a session CSV in the layout ``replay_samples`` reads."""

    header = ("t", *config.DISTANCE_COLUMNS, *config.EST_COLUMNS)

    def __init__(self, csv_path: str | Path):
        path = Path(csv_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(path, "x", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self.header)

    def write(self, sample: Sample, t: float | None = None) -> bool:
        """Write one sample. Samples missing an anchor are skipped."""
        feats = sample.features()
        if feats is None:
            return False
        est = list(sample.est[:3]) if sample.est else []
        est += [""] * (3 - len(est))
        self._writer.writerow([f"{time.time() if t is None else t:.3f}", *feats.tolist(), *est])
        self._file.flush()
        return True

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "SessionWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
