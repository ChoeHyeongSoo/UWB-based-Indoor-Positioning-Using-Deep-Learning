"""Compare module estimate, trilateration and trained models on the hold-out.

    python scripts/evaluate.py artifacts/dnn.pt artifacts/lstm.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from uwb_positioning import config
from uwb_positioning.evaluation import evaluate
from uwb_positioning.inference import Predictor
from uwb_positioning.training import holdout_start


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundles", nargs="*", help="model bundles to evaluate")
    ap.add_argument("--data", default=str(config.PROCESSED_DIR / "session_01.csv"))
    ap.add_argument("--test-fraction", type=float, default=None,
                    help="default: the fraction the bundles were trained with (0.2 without bundles)")
    ap.add_argument("--csv", help="also write the table to this file")
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    predictors = {Path(b).stem: Predictor.load(b) for b in args.bundles}
    fraction = args.test_fraction
    if fraction is None:
        trained = {p.meta.get("test_fraction") for p in predictors.values()} - {None}
        if len(trained) > 1:
            raise SystemExit(f"bundles were trained with different hold-outs {sorted(trained)}; pass --test-fraction")
        fraction = trained.pop() if trained else 0.2
    start = holdout_start(len(df), fraction)

    table = evaluate(df, predictors, start)
    print(f"hold-out: rows {start}..{len(df) - 1} of {args.data} (error = distance to the reference path)")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if args.csv:
        table.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
