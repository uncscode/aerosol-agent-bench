"""Qualify public author examples through the same monitor used for attempts."""

import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from aeroagentbench.evaluation import read_json, write_json

from .catalog import IDS, SOURCES, assignment, module

RUNNER = Path(__file__).with_name("runner.py").resolve()


def close(x, y):
    return (
        type(x) in (int, float)
        and abs(x) < 1e100
        and math.isclose(x, y, rel_tol=1e-5, abs_tol=1e-30)
    )


def qualify(source, seed=123):
    keys = [k for k in IDS if SOURCES[(int(k) - 1) % 5] == source]
    cases = {}
    expected = {}
    for k in keys:
        cases[k], expected[k] = assignment(k, seed)
        json.dumps((cases[k], expected[k]), allow_nan=False)
    if source == "general":
        return
    with TemporaryDirectory() as work:
        root = Path(work)
        write_json(root / "case.json", cases)
        (root / "solution.py").write_text(
            f"import sys\nsys.path.append({str(RUNNER.parents[1])!r})\nfrom problems.{source} import native\n"
            "def solve(key, inputs):\n    return native((int(key)-1)//5, inputs)\n"
        )
        subprocess.run(
            [sys.executable, "-I", str(RUNNER), "solution.py"],
            cwd=root,
            timeout=60,
            check=True,
        )
        rows = read_json(root / "results.json")
        calls = read_json(root / "events.json")["calls"]
        for k in keys:
            bank, index = module(k)
            if (
                k not in rows
                or rows[k].keys() != expected[k].keys()
                or not all(close(rows[k][n], v) for n, v in expected[k].items())
            ):
                raise ValueError((k, rows.get(k), expected[k]))
            for name in bank.KERNELS[index]:
                if not any(
                    fn.endswith("." + name) and fn.split(".")[0].lower() == source
                    for fn in calls[k]
                ):
                    raise ValueError((k, name, calls[k][:20]))


if __name__ == "__main__":
    for family in sys.argv[1:] or SOURCES:
        for seed in (123, 987):
            qualify(family, seed)
        print(family, "10 questions × 2 public inputs passed")
