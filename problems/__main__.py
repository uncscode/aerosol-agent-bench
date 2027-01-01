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
    "--docker",
    action="store_true",
    help="Pin local Docker images for attempts and replays",
)
p.add_argument(
    "--chat-model",
    help="One exact text model ID, requires --docker and AAB_CHAT_ENDPOINT",
)
p.add_argument(
    "--multistep", action="store_true", help="Add linked follow-up experiments"
)
p.add_argument(
    "--astra-only", action="store_true", help="Plan only the six Astra conditions"
)
p.add_argument(
    "--noise",
    type=float,
    help="Chamber log SD, implies multistep and defaults to Astra",
)
p.add_argument(
    "--calibration",
    action="store_true",
    help="Sample two open-choice sessions at --noise",
)
args = p.parse_args()
noisy = args.noise is not None
if args.calibration and not noisy:
    p.error("--calibration requires --noise")
if args.action != "prepare" and (
    args.multistep
    or args.astra_only
    or noisy
    or args.docker
    or args.chat_model is not None
):
    p.error("Select variant, models and execution environment only during preparation")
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
        astra_only=args.astra_only or (noisy and args.chat_model is None),
        chat_model=args.chat_model,
        sigma=args.noise,
        calibration=args.calibration,
        docker=args.docker,
    )
elif args.action == "blind":
    blind(root, args.name)
else:
    grade(root, args.name, args.action == "judge")
