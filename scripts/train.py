"""Train a model on a labelled session and save it as a bundle.

    python scripts/train.py --model dnn
    python scripts/train.py --model lstm
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from uwb_positioning import config
from uwb_positioning.inference import save_bundle
from uwb_positioning.training import train_model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["dnn", "lstm"], required=True)
    ap.add_argument("--data", default=str(config.PROCESSED_DIR / "session_01.csv"))
    ap.add_argument("-o", "--output", help="default: artifacts/<model>.pt")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--seq-length", type=int, default=config.SEQ_LENGTH)
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    result = train_model(df, args.model, epochs=args.epochs, patience=args.patience,
                         batch_size=args.batch_size, lr=args.lr, test_fraction=args.test_fraction,
                         seq_length=args.seq_length, seed=args.seed)
    out = Path(args.output) if args.output else config.ARTIFACT_DIR / f"{args.model}.pt"
    save_bundle(out, result.model, result.kind, result.model_kwargs, result.x_scaler,
                result.y_scaler, result.seq_length,
                meta={**result.meta, "data": Path(args.data).name})
    print(f"saved {out} (best epoch {result.meta['best_epoch']}, val loss {result.meta['best_val_loss']:.5f})")


if __name__ == "__main__":
    main()
