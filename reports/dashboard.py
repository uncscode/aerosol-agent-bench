"""Build a private, offline visualization of one AeroAgentBench suite."""

import argparse
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def timing(meta, telemetry, key):
    """Show optional T3 timestamps only when they agree with the recorded run."""
    if (
        not isinstance(telemetry, dict)
        or not telemetry
        or (
            telemetry.get("thread") != meta.get("thread")
            or telemetry.get("key") != key
            or telemetry.get("executedModel") != meta.get("executed_model")
        )
    ):
        return None
    try:
        start = datetime.fromisoformat(telemetry["startedAt"])
        end = datetime.fromisoformat(telemetry["completedAt"])
        if (
            start.tzinfo
            and end.tzinfo
            and math.isclose(
                (end - start).total_seconds(), meta["elapsed_s"], abs_tol=0.01
            )
        ):
            return start.timestamp()
    except (KeyError, ValueError, TypeError):
        pass
    return None


def collect(folder, row):
    """Include only fields needed by the chart, never raw transcripts or code."""
    data = dict(row)
    if row["status"] in {"pending", "invalid"}:
        return data
    meta = read(folder / "run.json")
    output = folder / "judgment"
    judged = row["status"] not in {"ready", "no_submission", "infra_error"}
    report = read(output / "report.json") if judged else {}
    review = read(output / "review.json") if report.get("automated_passed") else {}
    elapsed = meta.get("elapsed_s")
    try:
        telemetry = read(folder / "telemetry.json")
    except (OSError, ValueError):
        telemetry = {}
    data.update(
        model=meta.get("executed_model"),
        provider=meta.get("provider"),
        elapsed=elapsed,
        start=timing(meta, telemetry, row["case_id"]),
        auto=report.get("automated_passed"),
        scientific=review.get("scientific_passed"),
        intervention=review.get("intervention"),
        note=review.get("notes"),
        errors=report.get("submitted", {}).get("errors", []),
        replays=[
            {
                "passed": run["passed"],
                "native": run.get("native_passed"),
                "elapsed": run["elapsed_s"],
                "errors": run["errors"],
                "maxima": run.get("science", {}).get("max_relative_error", {}),
            }
            for run in report.get("replays", [])
        ],
    )
    return data


def build(root):
    # Reuse the CLI's validation of the plan, submission, judgment and review.
    result = subprocess.run(
        [sys.executable, "-m", "aeroagentbench", "suite", "summary", root],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode not in (0, 1) or not result.stdout:
        raise ValueError(result.stderr.strip() or "Cannot read suite summary")
    summary = json.loads(result.stdout)
    if summary["kind"] != "agent":
        raise ValueError("The evaluation dashboard requires a real agent suite")
    plan = read(root / "plan.json")
    data = {
        "seed": plan["seed"],
        "python": plan["environment"]["python_version"],
        "particula": plan["environment"]["packages"]["particula"],
        "runs": [collect(root / row["id"], row) for row in summary["runs"]],
    }
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    payload = json.dumps(data, allow_nan=False).replace("<", r"\u003c")
    html = template.replace("__SUITE_DATA__", payload)
    target = root / "dashboard.html"
    with NamedTemporaryFile("w", encoding="utf-8", dir=root, delete=False) as tmp:
        tmp.write(html)
    Path(tmp.name).replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    try:
        print(build(parser.parse_args().suite.resolve()))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
