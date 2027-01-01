"""Operate the 50-problem comparison."""

import argparse
from pathlib import Path

from aeroagentbench.evaluation import write_json

from .session import blind, grade, prepare, summary

p = argparse.ArgumentParser()
p.add_argument("root", type=Path)
p.add_argument("action", choices=["prepare", "judge", "skip", "blind", "summary"])
p.add_argument("name", nargs="?")
p.add_argument(
    "--multistep", action="store_true", help="Add linked follow-up experiments"
)
p.add_argument(
    "--astra-only", action="store_true", help="Plan only the six Astra conditions"
)
args = p.parse_args()
if args.action != "prepare" and (args.multistep or args.astra_only):
    p.error("Select variant and models only during preparation")
root = args.root.resolve()
if args.action == "summary":
    write_json(root / "summary.json", summary(root))
elif not args.name:
    p.error("Provide a seed, session ID or block")
elif args.action == "prepare":
    prepare(root, int(args.name), multistep=args.multistep, astra_only=args.astra_only)
elif args.action == "blind":
    blind(root, args.name)
else:
    grade(root, args.name, args.action == "judge")
