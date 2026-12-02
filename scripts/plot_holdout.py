"""Plot every method's hold-out positions against the reference path.

    python scripts/plot_holdout.py artifacts/dnn.pt artifacts/lstm.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from uwb_positioning import config  # noqa: E402
from uwb_positioning.evaluation import predict_all  # noqa: E402
from uwb_positioning.geometry import path_error  # noqa: E402
from uwb_positioning.inference import Predictor  # noqa: E402
from uwb_positioning.training import holdout_start  # noqa: E402

TITLES = {"module": "Module estimate", "trilateration": "Trilateration", "dnn": "DNN", "lstm": "LSTM"}
INK, MUTED, POINT = "#1f2328", "#59636e", "#2a6fbb"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundles", nargs="*", help="model bundles to plot")
    ap.add_argument("--data", default=str(config.PROCESSED_DIR / "session_01.csv"))
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("-o", "--output", default="docs/holdout.png")
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    start = holdout_start(len(df), args.test_fraction)
    preds = predict_all(df, {Path(b).stem: Predictor.load(b) for b in args.bundles})
    path = np.vstack([config.PATH_VERTICES, config.PATH_VERTICES[:1]])

    # One shared window for every panel, so the spread is comparable by eye.
    lo = config.ANCHOR_XY.min(axis=0) - 0.3
    hi = config.ANCHOR_XY.max(axis=0) + 0.3

    fig, axes = plt.subplots(1, len(preds), figsize=(3.1 * len(preds), 5.4), sharex=True, sharey=True)
    for ax, (name, xy) in zip(np.atleast_1d(axes), preds.items()):
        xy = xy[start:]
        xy = xy[~np.isnan(xy).any(axis=1)]
        err = path_error(xy, config.PATH_VERTICES)
        outside = ((xy < lo) | (xy > hi)).any(axis=1)
        ax.scatter(xy[:, 0], xy[:, 1], s=3, color=POINT, alpha=0.25, linewidths=0, rasterized=True)
        ax.plot(path[:, 0], path[:, 1], color=INK, linewidth=1.2)
        ax.scatter(config.ANCHOR_XY[:, 0], config.ANCHOR_XY[:, 1], marker="^", s=45,
                   facecolor="white", edgecolor=INK, linewidths=1.2, zorder=3)
        ax.set_title(TITLES.get(name, name), fontsize=11, color=INK, loc="left", pad=22)
        note = f"mean path error {err.mean():.3f} m"
        if outside.any():
            note += f" · {int(outside.sum())} outside view"
        ax.text(0, 1.02, note, transform=ax.transAxes, fontsize=8.5, color=MUTED)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)", fontsize=9, color=MUTED)
        ax.tick_params(labelsize=8, colors=MUTED, length=0)
        ax.grid(color="#e6e8eb", linewidth=0.6)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("y (m)", fontsize=9, color=MUTED)
    fig.suptitle(f"Hold-out positions (last {args.test_fraction:.0%} of the session, {len(df) - start:,} samples)"
                 "  —  line: reference path, triangles: anchors",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor="white")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
