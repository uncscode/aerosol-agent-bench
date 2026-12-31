"""Prepare, inspect and score matched activation studies."""

import argparse
from pathlib import Path

from aeroagentbench.evaluation import write_json

from .coating import NOISE
from .pilot import ARMS, blind, grade, match, prepare, qualify, summarize

parser = argparse.ArgumentParser()
parser.add_argument(
    "action",
    choices=["match", "qualify", "prepare", "judge", "skip", "blind", "summary"],
)
parser.add_argument("root", type=Path, nargs="?")
parser.add_argument("--source", type=Path)
parser.add_argument("--seed", type=int)
parser.add_argument("--coating", type=int, choices=NOISE)
parser.add_argument("--arm", choices=ARMS)
parser.add_argument("--deny", action="store_true")
args = parser.parse_args()
if args.action == "qualify":
    qualify()
elif not args.root:
    parser.error("Specify a private root")
elif args.action == "match":
    if not args.source:
        parser.error("Specify --source")
    match(args.root.resolve(), args.source.resolve())
elif args.action == "prepare":
    if args.seed is None:
        parser.error("Specify --seed")
    prepare(args.root.resolve(), args.seed, args.coating)
elif args.action in ("judge", "skip"):
    if args.arm is None:
        parser.error("Specify --arm")
    grade(args.root.resolve(), args.arm, args.action == "judge", args.deny)
elif args.action == "blind":
    blind(args.root.resolve())
else:
    root = args.root.resolve()
    write_json(root / "summary.json", summarize(root))
