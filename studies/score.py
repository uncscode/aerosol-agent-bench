"""Independent numerical judges and trusted replay. No agent invocation here."""

import math
import os
import signal
import subprocess
import sys
from pathlib import Path

from aeroagentbench.evaluation import digest, read_json, write_json

from .physics import NAMES, packet


def discovery(claim, truth):
    if not (
        isinstance(claim, list)
        and all(x in NAMES for x in claim)
        and len(set(claim)) == len(claim)
    ):
        return 0.0
    return 3 * len(set(claim) & set(truth)) / len(set(claim) | set(truth))


def prediction(claim, truth, points):
    if not isinstance(claim, list) or len(claim) != 2:
        return 0.0

    def credit(x, y):
        if type(x) not in (float, int) or not x > 0:
            return 0.0
        return math.exp(-abs(math.log(x) - math.log(y)) / 0.10)

    return points * sum(credit(x, y) for x, y in zip(claim, truth, strict=True)) / 2


def grade(row, truth):
    if not isinstance(row, dict):
        row = {}
    return {
        "discovery": discovery(row.get("active"), truth["active"]),
        "forecast": prediction(row.get("forecast"), truth["forecast"], 3),
        "intervention": prediction(row.get("intervention"), truth["intervention"], 2),
    }


def replay(source, data, path, timeout=60):
    path.mkdir()
    (path / "solution.py").write_bytes(source)
    write_json(path / "case.json", data)
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        MPLBACKEND="Agg",
        VIRTUAL_ENV=sys.prefix,
        PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}",
    )
    with (
        (path / "log").open("wb") as stream,
        subprocess.Popen(
            [sys.executable, "-I", "solution.py"],
            cwd=path,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as proc,
    ):
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            raise ValueError("timeout")
        if proc.returncode:
            raise ValueError(f"script exit {proc.returncode}")
    if read_json(path / "case.json") != data:
        raise ValueError("changed case")
    rows = read_json(path / "results.json")
    if not isinstance(rows, dict):
        raise TypeError("expected an object")
    return rows


def agrees(a, b, field=None):
    if type(a) in (float, int) and type(b) in (float, int):
        # N and M differ by many orders of magnitude in SI.
        return math.isclose(a, b, rel_tol=1e-7)
    if isinstance(a, list) and isinstance(b, list):
        if field == "active" and all(name in NAMES for name in a + b):
            return sorted(a) == sorted(b)
        return len(a) == len(b) and all(agrees(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(agrees(a[k], b[k], k) for k in a)
    return type(a) is type(b) and a == b


def artifacts(folder):
    return {
        p: digest(folder / p)
        for p in ["TASK.md", "case.json", "solution.py", "report.md", "results.json"]
        if (folder / p).is_file()
    }


def judge(folder, out, run, level, execute, plan_hash):
    files = artifacts(folder)
    if files.get("case.json") != run["case"] or files.get("TASK.md") != run["prompt"]:
        raise ValueError("changed input")
    out.mkdir(parents=True)
    scores = []
    errors = []
    for index, key in enumerate(run["keys"]):
        data, truth = packet(key, level)
        try:
            if not execute or errors:
                raise ValueError("no replay")
            original = read_json(folder / "results.json")
            rows = replay((folder / "solution.py").read_bytes(), data, out / str(index))
            if not index and not agrees(rows, original):
                raise ValueError("non-reproducible submission")
        except (ValueError, TypeError, OSError, RecursionError, OverflowError) as exc:
            errors.append(str(exc))
            rows = {}
        scores.append({k: grade(rows.get(k), target) for k, target in truth.items()})
    if files != artifacts(folder):
        raise ValueError("changed during replay")
    cases = {
        k: {m: (a[m] + scores[1][k][m]) / 2 for m in a} for k, a in scores[0].items()
    }
    result = {
        "files": files,
        "errors": errors,
        "replicates": scores,
        "cases": cases,
        "grader": digest(Path(__file__)),
        "plan": plan_hash,
    }
    write_json(out / "grade.json", result)
    return result
