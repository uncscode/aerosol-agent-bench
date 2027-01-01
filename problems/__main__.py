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
models = p.add_mutually_exclusive_group()
models.add_argument(
    "--opus-only",
    action="store_true",
    help="Plan only Claude Opus 5.6 across all six conditions",
)
models.add_argument(
    "--astra-only", action="store_true", help="Plan only the six Astra conditions"
)
p.add_argument(
    "--noise",
    type=float,
    help="Chamber log SD, implies --multistep and defaults to Astra",
)
p.add_argument(
    "--calibration",
    action="store_true",
    help="Sample two open-choice sessions at --noise",
)
args = p.parse_args()
noisy = args.noise is not None
if args.calibration and args.opus_only:
    p.error("Calibration requires Astra")
if args.calibration and not noisy:
    p.error("--calibration requires --noise")
if args.action != "prepare" and (
    args.multistep or args.astra_only or args.opus_only or noisy
):
    p.error("Select variant and models only during preparation")
root = args.root.resolve()
if args.action == "summary":
    write_json(root / "summary.json", summary(root))
elif not args.name:
    p.error("Provide a seed, session ID or block")
elif args.action == "prepare":
    prepare(
        root,
        int(args.name),
        multistep=args.multistep or noisy,
        astra_only=args.astra_only or (noisy and not args.opus_only),
        opus_only=args.opus_only,
        sigma=args.noise,
        calibration=args.calibration,
    )
elif args.action == "blind":
    blind(root, args.name)
else:
    grade(root, args.name, args.action == "judge")
