"""One local ten-puzzle pilot, with an external private bank."""

import argparse
from pathlib import Path

from aeroagentbench.evaluation import write_json

from .session import grade, prepare, summary

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("root", type=Path)
p.add_argument("action", choices=("prepare", "judge", "skip", "summary"))
p.add_argument("--bank", type=Path)
args = p.parse_args()
root = args.root.resolve()
if args.action == "prepare":
    if not args.bank:
        p.error("Pass --bank with the reviewed private JSON file")
    prepare(root, args.bank)
elif args.action == "summary":
    result = summary(root)
    write_json(root / "summary.json", result)
    print(f"{result['score']:.3f}/10")
else:
    grade(root, execute=args.action == "judge")
