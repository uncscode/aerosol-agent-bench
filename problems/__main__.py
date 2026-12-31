"""Operate the 50-problem comparison."""

import argparse
from pathlib import Path

from aeroagentbench.evaluation import write_json

from .session import blind, grade, prepare, summary

p = argparse.ArgumentParser()
p.add_argument("root", type=Path)
p.add_argument("action", choices=["prepare", "judge", "skip", "blind", "summary"])
p.add_argument("name", nargs="?")
args = p.parse_args()
root = args.root.resolve()
if args.action == "summary":
    write_json(root / "summary.json", summary(root))
elif not args.name:
    p.error("Provide a seed, session ID or block")
elif args.action == "prepare":
    prepare(root, int(args.name))
elif args.action == "blind":
    blind(root, args.name)
else:
    grade(root, args.name, args.action == "judge")
