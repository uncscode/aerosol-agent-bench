"""Operate one Docker participant workspace. See docs/docker.md."""

import argparse
from pathlib import Path

from .attempt import run_one

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "action",
    choices=("submit", "agent"),
    help="submit a T3 script or run a text-only agent",
)
parser.add_argument("root", type=Path)
parser.add_argument("name")
args = parser.parse_args()
run_one(args.root.resolve(), args.name, chat=args.action == "agent")
