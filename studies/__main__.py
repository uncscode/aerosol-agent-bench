"""Prepare a private calibration or paired evaluation."""

import argparse
from pathlib import Path

from . import prepare
from .physics import LEVELS

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=["calibration", "evaluation"])
    parser.add_argument("level", type=float, choices=LEVELS)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    prepare(args.root.resolve(), args.phase, args.level, args.seed)
