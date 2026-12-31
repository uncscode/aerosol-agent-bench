"""Prepare and score local batches. T3 controls when each agent runs."""

import fcntl
import json
import math
import random
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .catalog import ROOT, catalog, resolve
from .evaluation import (
    FILES,
    binding_for,
    digest,
    environment,
    judge,
    read_json,
    replay_input,
    write_json,
)


def fingerprint(task):
    return [
        digest(path)
        for path in (
            task.case,
            task.directory / "prompt.md",
            replay_input(task),
        )
    ]


def prepare_suite(args):
    tasks = catalog()
    cases = args.case or list(tasks)
    if not cases or len(set(cases)) != len(cases) or args.repeat < 1:
        raise ValueError("Choose distinct cases and a positive repetition count")
    runs = [
        {"id": f"{key}-r{i:03}", "case_id": key, "inputs": fingerprint(tasks[key])}
        for i in range(1, args.repeat + 1)
        for key in cases
    ]
    random.Random(args.seed).shuffle(runs)
    args.root.mkdir(mode=0o700, parents=True)
    for run in runs:
        path = tasks[run["case_id"]].prepare(args.root / run["id"] / "attempt")
        run["prompt_sha256"] = digest(path)
    plan = {
        "kind": "smoke" if args.operation == "smoke" else "agent",
        "seed": args.seed,
        "runs": runs,
        "environment": environment(),
    }
    write_json(args.root / "plan.json", plan)
    if args.operation == "prepare":
        print(args.root / "plan.json")
        return 0
    return process(args)


def generate_fixture(folder, task):
    """Only public smoke plans can generate missing submissions."""
    attempt = folder / "attempt"
    fixture = ROOT / "tests" / "fixtures" / task.family
    for name in ("solution.py", "interpretation.md"):
        shutil.copyfile(fixture / name, attempt / name)
    try:
        with (folder / "fixture.log").open("wb") as log:
            subprocess.run(
                [sys.executable, "-I", "solution.py"],
                cwd=attempt,
                check=True,
                timeout=30,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    except subprocess.SubprocessError as exc:
        record(folder, {"outcome": "fixture_error", "error": str(exc)})
    else:
        record(folder, {"outcome": "submitted"})


def artifacts(folder):
    return {name: digest(folder / name) for name in FILES if (folder / name).is_file()}


def record(folder, metadata):
    metadata["files"] = artifacts(folder / "attempt")
    write_json(folder / "run.json", metadata)


def record_agent(args):
    with (args.root / "plan.json").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return record_locked(args)


def record_locked(args):
    plan = read_json(args.root / "plan.json")
    if plan["kind"] != "agent" or args.id not in {r["id"] for r in plan["runs"]}:
        raise ValueError("Expected an agent attempt ID from plan.json")
    if args.elapsed is not None and (
        not math.isfinite(args.elapsed) or args.elapsed < 0
    ):
        raise ValueError("Expected finite nonnegative elapsed seconds")
    if not args.thread.strip():
        raise ValueError("Record the T3 thread link")
    for run in plan["runs"]:
        path = args.root / run["id"] / "run.json"
        if not path.exists():
            continue
        try:
            thread = read_json(path)["thread"]
        except (ValueError, KeyError, TypeError):
            # This record will be shown as invalid in the batch summary.
            continue
        if thread == args.thread:
            raise ValueError("T3 thread already recorded in this suite")
    record(
        args.root / args.id,
        {
            "outcome": args.outcome,
            "thread": args.thread,
            "provider": args.provider,
            "executed_model": args.model,
            "elapsed_s": args.elapsed,
            "notes": args.notes,
        },
    )
    return 0


def evaluate_run(folder, run, execute, plan):
    task = resolve(run["case_id"])
    attempt = folder / "attempt"
    result = folder / "judgment"
    if not (folder / "run.json").exists():
        if execute and plan["kind"] == "smoke":
            generate_fixture(folder, task)
        else:
            return "pending"
    meta = read_json(folder / "run.json")
    if meta["outcome"] in ("no_submission", "infra_error", "fixture_error"):
        return meta["outcome"]
    if meta["outcome"] != "submitted":
        raise ValueError("Unknown attempt outcome")
    if (
        fingerprint(task) != run["inputs"]
        or digest(attempt / "TASK.md") != run["prompt_sha256"]
    ):
        raise ValueError("Task changed since preparation")
    if artifacts(attempt) != meta["files"]:
        raise ValueError("Submission changed after recording")
    binding = binding_for(folder)
    if not result.exists():
        if not execute:
            return "ready"
        # Publish complete reports only. A stopped batch can resume between cases.
        with TemporaryDirectory(dir=folder) as tmp:
            work = Path(tmp) / "result"
            judge(attempt, work, [], 30, task.id, binding=binding)
            work.rename(result)
    path = result / "report.json"
    report = read_json(path)
    if report["case_id"] != task.id or report["submission_sha256"] != meta["files"]:
        raise ValueError("Report does not match this submission")
    if report["binding"] != binding:
        raise ValueError("Report belongs to a different plan or recorded attempt")
    if any(report[k] != v for k, v in plan["environment"].items()):
        raise ValueError("Report grading environment differs from plan")
    if artifacts(result / "submitted") != meta["files"]:
        raise ValueError("Archived submission changed")
    if not report["automated_passed"]:
        return "failed"
    if not (result / "review.json").exists():
        return "needs_review"
    review = read_json(result / "review.json")
    if review["report_sha256"] != digest(path):
        raise ValueError("Review does not match report")
    if not review["scientific_passed"]:
        return "review_failed"
    return {None: "unknown_intervention", False: "assisted", True: "unassisted"}[
        review["unassisted_success"]
    ]


def process(args):
    plan = read_json(args.root / "plan.json")
    if plan.get("environment") != environment():
        raise ValueError("Grading environment changed. Use a new plan for regrading.")
    rows = []
    for run in plan["runs"]:
        row = {"id": run["id"], "case_id": run["case_id"]}
        try:
            row["status"] = evaluate_run(
                args.root / run["id"], run, args.operation != "summary", plan
            )
        except (OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
            row.update(status="invalid", error=str(exc))
        rows.append(row)
    counts = Counter(row["status"] for row in rows)
    result = {
        "kind": plan["kind"],
        "planned": len(rows),
        "counts": counts,
        "runs": rows,
    }
    if args.operation != "summary":
        print(json.dumps({"planned": len(rows), "counts": counts}))
    else:
        print(json.dumps(result, indent=2))
    bad = {
        "fixture_error",
        "invalid",
        "failed",
        "review_failed",
        "no_submission",
        "infra_error",
    }
    return int(bool(bad.intersection(counts)))


def add_suite_commands(sub):
    suite = sub.add_parser("suite", help="Prepare, record and evaluate a batch")
    commands = suite.add_subparsers(dest="operation", required=True)
    for name, handler, help_text in [
        ("prepare", prepare_suite, "Create a randomized plan for fresh T3 attempts"),
        ("smoke", prepare_suite, "Prepare and judge public fixtures without agents"),
        ("record", record_agent, "Record a completed T3 attempt"),
        ("judge", process, "Replay trusted recorded submissions and resume a batch"),
        ("summary", process, "Print JSON for all planned attempts without execution"),
    ]:
        cmd = commands.add_parser(name, help=help_text)
        cmd.set_defaults(execute=handler)
        cmd.add_argument("root", type=Path)
        if name in ("prepare", "smoke"):
            cmd.add_argument("--case", action="append", choices=catalog(), metavar="ID")
            cmd.add_argument("--repeat", type=int, default=1)
            cmd.add_argument("--seed", type=int, default=0)
        if name == "record":
            cmd.add_argument("id")
            cmd.add_argument("--thread", required=True)
            cmd.add_argument("--provider")
            cmd.add_argument("--model", help="Executed model when verified")
            cmd.add_argument("--elapsed", type=float)
            cmd.add_argument("--notes")
            cmd.add_argument(
                "--outcome",
                required=True,
                choices=["submitted", "no_submission", "infra_error"],
            )
