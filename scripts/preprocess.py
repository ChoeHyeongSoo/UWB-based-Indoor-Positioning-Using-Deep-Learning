"""Label a raw session: ground truth on the reference path + outlier flags.

    python scripts/preprocess.py data/hw/raw/session_01.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from uwb_positioning import config
from uwb_positioning.preprocess import label_session


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", help="raw session CSV")
    ap.add_argument("-o", "--output", help="default: data/hw/processed/<raw name>")
    ap.add_argument("--clusters", type=int, default=40)
    ap.add_argument("--n-std", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    out = Path(args.output) if args.output else config.PROCESSED_DIR / Path(args.raw).name
    df = label_session(pd.read_csv(args.raw), n_clusters=args.clusters, n_std=args.n_std, seed=args.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    n_out = int(df["is_outlier"].sum())
    print(f"{len(df)} samples, {n_out} outliers ({n_out / len(df):.1%}) -> {out}")


if __name__ == "__main__":
    main()
