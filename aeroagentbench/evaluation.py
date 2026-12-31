"""Local evaluation of trusted aerosol submissions. No sandbox is provided."""

import hashlib
import json
import math
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

from .catalog import DEFAULT, ROOT, resolve
from .observe import check_native

OBSERVER = Path(__file__).with_name("observe.py")
FILES = ("case.json", "solution.py", "results.json", "figure.png", "interpretation.md")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    # Atomic no-overwrite publication on the local filesystem.
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent) as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")
        file.flush()
        os.link(file.name, path)


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def read_json(path):
    def reject(value):
        raise ValueError(f"invalid JSON number {value}")

    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=unique_keys,
        parse_constant=reject,
    )


def check_artifacts(folder, case, task, *, submitted=False):
    """Check original artifacts or a replay, retaining all independent errors."""
    errors = []
    report = {"errors": errors}
    try:
        rows = read_json(folder / "results.json")
        report["science"] = task.judge.grade(case, rows)
        errors.extend(report["science"]["errors"])
        if task.family == "dilution" and not submitted and report["science"]["passed"]:
            evidence = read_json(folder / "native.json")
            native_errors = check_native(case, rows, evidence)
            report["native_passed"] = not native_errors
            errors.extend(native_errors)
    except (OSError, ValueError, RecursionError) as exc:
        errors.append(f"Results or native evidence invalid: {exc}")

    try:
        with Image.open(folder / "figure.png", formats=["PNG"]) as figure:
            figure.load()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        errors.append(f"Invalid figure.png: {exc}")

    try:
        actual_case = read_json(folder / "case.json")
        task.judge.validate_case(actual_case)
        if actual_case != case:
            errors.append("case.json differs from task input")
        if submitted:
            explanation = (folder / "interpretation.md").read_text(encoding="utf-8")
            if not explanation.strip():
                errors.append("Empty interpretation.md")
    except (OSError, ValueError, RecursionError) as exc:
        errors.append(f"Invalid submission: {exc}")
    report["passed"] = not errors
    return report


def replay(source, case, folder, timeout, task):
    """Run only the script and case in a new directory. Preserve failed output."""
    folder.mkdir()
    shutil.copyfile(source, folder / "solution.py")
    write_json(folder / "case.json", case)
    case_hash = digest(folder / "case.json")
    env = os.environ.copy()
    env.update(
        MPLBACKEND="Agg",
        VIRTUAL_ENV=sys.prefix,
        PATH=str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", ""),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    start = time.monotonic()
    timed_out = False
    with (
        (folder / "replay.log").open("wb") as log,
        subprocess.Popen(
            [
                sys.executable,
                "-I",
                str(OBSERVER) if task.family == "dilution" else "solution.py",
            ],
            cwd=folder,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as proc,
    ):
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    run = {
        "directory": folder.name,
        "case_sha256": case_hash,
        "elapsed_s": time.monotonic() - start,
        "exit_code": proc.returncode,
        "timed_out": timed_out,
    }
    if timed_out or proc.returncode:
        error = "Replay timed out" if timed_out else "Replay failed, see replay.log"
        return dict(run, passed=False, errors=[error])
    return {**run, **check_artifacts(folder, case, task)}


def environment():
    """Identify the implementation and installed scientific environment."""
    return {
        "python": sys.executable,
        "python_version": platform.python_version(),
        "packages": {
            pkg: version(pkg)
            for pkg in ("particula", "numpy", "scipy", "matplotlib", "pillow")
        },
        "lock_sha256": digest(ROOT / "uv.lock"),
        "judge_sha256": {
            file.name: digest(file) for file in sorted(OBSERVER.parent.glob("*.py"))
        },
    }


def replay_input(task):
    """Vary the optional observations or mode count even for full inputs."""
    alternate = task.directory / "replay.json"
    if task.family == "inference" and len(read_json(task.case)) == 3:
        return task.case.with_name("01.json")
    if task.family == "lognormal" and len(read_json(task.case)["modes"]) == len(
        read_json(alternate)["modes"]
    ):
        return task.case.with_name("01.json")
    return alternate


def binding_for(folder):
    return {
        "id": folder.name,
        "run_sha256": digest(folder / "run.json"),
        "plan_sha256": digest(folder.parent / "plan.json"),
    }


def judge(
    submission: Path,
    output: Path,
    variants: list[Path],
    timeout: float,
    case_id=DEFAULT,
    *,
    binding=None,
):
    task = resolve(case_id)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Timeout must be finite and positive")
    if not submission.is_dir():
        raise ValueError("Expected a submission directory")
    cases = [read_json(path) for path in [task.case, replay_input(task), *variants]]
    for case in cases:
        task.judge.validate_case(case)
    output.mkdir(mode=0o700, parents=True)
    original = output / "submitted"
    original.mkdir()
    hashes = {}
    for name in FILES:
        if (submission / name).is_file():
            shutil.copyfile(submission / name, original / name)
            hashes[name] = digest(original / name)

    submitted = check_artifacts(original, cases[0], task, submitted=True)
    replays = []
    if "solution.py" in hashes:
        for index, case in enumerate(cases):
            folder = output / ("base" if index == 0 else f"variant-{index}")
            replays.append(
                replay(original / "solution.py", case, folder, timeout, task)
            )
            if replays[-1]["timed_out"]:
                break
    else:
        submitted["errors"].append("Missing solution.py")
        submitted["passed"] = False

    if submitted["passed"] and replays[0]["passed"]:
        rows = read_json(original / "results.json")
        replayed = read_json(output / "base" / "results.json")
        # Each correct inference has a unique set, with irrelevant array order.
        if task.family != "inference":
            compare_numeric(rows, replayed, replays[0])

    passed = submitted["passed"] and all(run["passed"] for run in replays)
    report = {
        "task": f"{task.family}-v1",
        "case_id": task.id,
        "isolation": "none",
        **environment(),
        "binding": binding,
        "prompt_template_sha256": digest(task.directory / "prompt.md"),
        "planned_replays": len(cases),
        "submission_sha256": hashes,
        "timeout_s": timeout,
        "submitted": submitted,
        "replays": replays,
        "automated_passed": passed,
        "status": "needs_review" if passed else "failed",
    }
    write_json(output / "report.json", report)
    return report


def compare_numeric(rows, replayed, run):
    for index, (left, right) in enumerate(zip(rows, replayed, strict=True)):
        for field in left:
            tol = 1e-10 if field == "mass_kg" else 1e-6
            if not math.isclose(left[field], right[field], rel_tol=tol):
                run["errors"].append(f"{field} differs from submission in row {index}")
                run["passed"] = False
