"""Real-time positioning: tag ranges -> model -> coordinates.

    python scripts/realtime.py artifacts/lstm.pt --port COM4
    python scripts/realtime.py artifacts/lstm.pt --replay data/hw/raw/session_01.csv

``--replay`` feeds a recorded session through exactly the same code path, so
the pipeline can be checked without the hardware.
"""
from __future__ import annotations

import argparse
import csv
import queue
import threading
from typing import Iterator

import numpy as np

from uwb_positioning import config
from uwb_positioning.inference import Predictor
from uwb_positioning.serial_io import Sample, replay_samples, serial_samples


def positions(samples: Iterator[Sample], predictor: Predictor):
    """Yield ``(model_xy, module_xy or None)`` for every sample with a full window."""
    stream = predictor.stream()
    for sample in samples:
        feats = sample.features(predictor.anchor_ids)
        if feats is None:
            continue
        xy = stream.push(feats)
        if xy is None:
            continue
        module = np.array(sample.est[:2]) if sample.est and len(sample.est) >= 2 else None
        yield xy, module


def run_headless(results, out_path: str | None, quiet: bool) -> None:
    writer = out_file = None
    if out_path:
        out_file = open(out_path, "w", newline="")
        writer = csv.writer(out_file)
        writer.writerow(["x", "y", "est_x", "est_y"])
    n = 0
    try:
        for xy, module in results:
            n += 1
            mx, my = (module if module is not None else ("", ""))
            if writer:
                writer.writerow([f"{xy[0]:.4f}", f"{xy[1]:.4f}", mx, my])
            if not quiet:
                extra = f"   module X={mx:.2f} Y={my:.2f}" if module is not None else ""
                print(f"model X={xy[0]:.2f} Y={xy[1]:.2f}{extra}")
    except KeyboardInterrupt:
        pass
    finally:
        if out_file:
            out_file.close()
    print(f"{n} positions" + (f" -> {out_path}" if out_path else ""))


def run_plot(results, trail: int) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    q: queue.Queue = queue.Queue()
    threading.Thread(target=lambda: [q.put(r) for r in results], daemon=True).start()

    fig, ax = plt.subplots(figsize=(6, 8))
    ax.scatter(config.ANCHOR_XY[:, 0], config.ANCHOR_XY[:, 1], marker="^", s=80, c="k", label="Anchors")
    for a in config.ANCHORS:
        ax.annotate(a.id, (a.x, a.y), textcoords="offset points", xytext=(5, 5))
    loop = np.vstack([config.PATH_VERTICES, config.PATH_VERTICES[:1]])
    ax.plot(loop[:, 0], loop[:, 1], "k--", lw=1, label="Reference path")
    module_line, = ax.plot([], [], "o-", c="tab:red", ms=3, lw=0.8, alpha=0.6, label="Module estimate")
    model_line, = ax.plot([], [], "o-", c="tab:blue", ms=3, lw=0.8, label="Model")
    head, = ax.plot([], [], "o", c="tab:blue", ms=9)
    ax.set_xlim(config.ANCHOR_XY[:, 0].min() - 0.5, config.ANCHOR_XY[:, 0].max() + 0.5)
    ax.set_ylim(config.ANCHOR_XY[:, 1].min() - 0.5, config.ANCHOR_XY[:, 1].max() + 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="upper right")

    model_pts: list = []
    module_pts: list = []

    def update(_frame):
        while not q.empty():
            xy, module = q.get()
            model_pts.append(xy)
            if module is not None:
                module_pts.append(module)
        del model_pts[:-trail], module_pts[:-trail]
        if model_pts:
            m = np.array(model_pts)
            model_line.set_data(m[:, 0], m[:, 1])
            head.set_data(m[-1:, 0], m[-1:, 1])
        if module_pts:
            h = np.array(module_pts)
            module_line.set_data(h[:, 0], h[:, 1])
        return module_line, model_line, head

    _anim = FuncAnimation(fig, update, interval=100, blit=True, cache_frame_data=False)
    plt.show()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundle", help="model bundle from scripts/train.py")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--port", default=config.SERIAL_PORT, help="serial port of the tag")
    src.add_argument("--replay", help="recorded session CSV to play back instead of the serial port")
    ap.add_argument("--baud", type=int, default=config.SERIAL_BAUD)
    ap.add_argument("--interval", type=float, default=None,
                    help="seconds between replayed samples (default 0.1 with the plot, 0 without)")
    ap.add_argument("--no-plot", action="store_true", help="print coordinates instead of plotting")
    ap.add_argument("--out", help="with --no-plot: write coordinates to this CSV")
    ap.add_argument("--quiet", action="store_true", help="with --no-plot: do not print every position")
    ap.add_argument("--trail", type=int, default=100, help="points kept on the plot")
    args = ap.parse_args()

    predictor = Predictor.load(args.bundle)
    if args.replay:
        interval = args.interval if args.interval is not None else (0.0 if args.no_plot else 0.1)
        samples = replay_samples(args.replay, interval)
    else:
        samples = serial_samples(args.port, args.baud)

    results = positions(samples, predictor)
    if args.no_plot:
        run_headless(results, args.out, args.quiet)
    else:
        run_plot(results, args.trail)


if __name__ == "__main__":
    main()
