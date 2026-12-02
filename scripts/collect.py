"""Record ranges from the tag into a raw session CSV.

    python scripts/collect.py data/hw/raw/session_02.csv --port COM4
"""
from __future__ import annotations

import argparse

from uwb_positioning import config
from uwb_positioning.serial_io import SessionWriter, serial_samples


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output", help="CSV to create (must not exist)")
    ap.add_argument("--port", default=config.SERIAL_PORT)
    ap.add_argument("--baud", type=int, default=config.SERIAL_BAUD)
    args = ap.parse_args()

    written = skipped = 0
    with SessionWriter(args.output) as writer:
        try:
            for sample in serial_samples(args.port, args.baud):
                if writer.write(sample):
                    written += 1
                else:
                    skipped += 1
                if (written + skipped) % 100 == 0:
                    print(f"\r{written} samples ({skipped} incomplete skipped)", end="", flush=True)
        except KeyboardInterrupt:
            pass
    print(f"\nwrote {written} samples to {args.output} ({skipped} incomplete skipped)")


if __name__ == "__main__":
    main()
