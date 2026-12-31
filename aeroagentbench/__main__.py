"""Prepare a T3 task, judge a trusted submission, or record an expert review."""

import argparse
import shlex
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare(workspace):
    from .evaluation import TASK

    workspace = workspace.resolve()
    workspace.mkdir(mode=0o700, parents=True)
    shutil.copyfile(TASK / "case.json", workspace / "case.json")
    wrapper = Path.home() / ".local/bin/dev-run"
    prefix = [str(wrapper), "light", "--"] if wrapper.is_file() else []
    prompt = (TASK / "prompt.md").read_text(encoding="utf-8")
    rendered = prompt.format(
        workspace=workspace,
        python=shlex.quote(sys.executable),
        command=shlex.join([*prefix, sys.executable, "solution.py"]),
    )
    (workspace / "TASK.md").write_text(rendered, encoding="utf-8")
    print(workspace / "TASK.md")


def review(args):
    from .evaluation import digest, read_json, write_json

    path = args.output / "report.json"
    report = read_json(path)
    if (
        report.get("task") != "dilution-v1"
        or report.get("automated_passed") is not True
    ):
        raise ValueError("Review requires a passing automated report")
    if not args.notes.strip():
        raise ValueError("Include evidence for the review decisions")
    for name, expected in report["submission_sha256"].items():
        if digest(args.output / "submitted" / name) != expected:
            raise ValueError(f"Submitted {name} changed since evaluation")
    passed = args.figure == args.interpretation == "pass"
    unassisted = {"yes": False, "no": True, "unknown": None}[args.intervention]
    result = {
        "report_sha256": digest(path),
        "figure": args.figure,
        "interpretation": args.interpretation,
        "notes": args.notes,
        "intervention": args.intervention,
        "scientific_passed": passed,
        "unassisted_success": passed and unassisted,
    }
    write_json(args.output / "review.json", result)
    print(args.output / "review.json")
    return 0 if passed else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    new = sub.add_parser(
        "prepare", help="Create a fresh public dilution task directory"
    )
    new.add_argument("workspace", type=Path)
    evaluate = sub.add_parser(
        "judge", help="Execute a trusted local submission without a sandbox"
    )
    evaluate.add_argument("submission", type=Path)
    evaluate.add_argument(
        "--out", type=Path, required=True, help="New private report directory"
    )
    evaluate.add_argument(
        "--variant",
        type=Path,
        action="append",
        default=[],
        help="Additional case JSON to replay (repeatable)",
    )
    evaluate.add_argument(
        "--timeout", type=float, default=30, help="Seconds per replay"
    )
    expert = sub.add_parser("review", help="Add an expert decision to a passing report")
    expert.add_argument("output", type=Path)
    for criterion in ("figure", "interpretation"):
        expert.add_argument("--" + criterion, choices=["pass", "fail"], required=True)
    expert.add_argument(
        "--intervention", choices=["yes", "no", "unknown"], required=True
    )
    expert.add_argument("--notes", required=True)
    args = parser.parse_args(argv)
    if Path(sys.prefix).resolve() != ROOT / ".venv":
        parser.error(
            "Run with the project interpreter .venv/bin/python -m aeroagentbench"
        )
    try:
        if args.action == "prepare":
            prepare(args.workspace)
            return 0
        if args.action == "review":
            return review(args)
        from .evaluation import judge

        report = judge(args.submission, args.out, args.variant, args.timeout)
        print(report["status"], args.out / "report.json")
        for item in [report["submitted"], *report["replays"]]:
            for error in item["errors"]:
                print(item.get("directory", "submitted"), error)
        return 0 if report["automated_passed"] else 1
    except (OSError, ValueError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
