"""Exercise the public example and deliberately broken submissions locally."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from aeroagentbench.__main__ import main
from aeroagentbench.catalog import DEFAULT, resolve
from aeroagentbench.evaluation import judge, read_json, write_json

FIXTURE = Path(__file__).parent / "fixtures" / "dilution"


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    path = tmp_path_factory.mktemp("public") / "attempt"
    assert main(["prepare", str(path)]) == 0
    assert sys.executable in (path / "TASK.md").read_text()
    assert {p.name for p in path.iterdir()} == {"case.json", "TASK.md"}
    for name in ("solution.py", "interpretation.md"):
        shutil.copyfile(FIXTURE / name, path / name)
    subprocess.run([sys.executable, "solution.py"], cwd=path, check=True, timeout=30)
    return path


@pytest.fixture
def submission(tmp_path, example):
    return shutil.copytree(example, tmp_path / "attempt")


def test_judge_variant_and_review(tmp_path, submission):
    case = read_json(resolve(DEFAULT).case)
    variant = tmp_path / "other.json"
    write_json(
        variant,
        case
        | {
            "sample_m3": 0.00025,
            "chamber_m3": 0.045,
            "times_s": [0, 30, 180],
            "flows_m3_s": [0, 1 / 30000],
            "mass_kg": 2.2e-18,
        },
    )
    out = tmp_path / "evidence"
    args = ["judge", str(submission), "--out", str(out), "--variant", str(variant)]
    assert main(args) == 0
    report = read_json(out / "report.json")
    assert report["status"] == "needs_review"
    assert report["python"] == sys.executable
    assert report["isolation"] == "none"
    assert len(report["replays"]) == report["planned_replays"] == 3
    assert read_json(out / "variant-2" / "case.json") == read_json(variant)
    assert all(run["native_passed"] for run in report["replays"])
    assert (out / "variant-1" / "figure.png").is_file()
    assert not (out / "base" / "interpretation.md").exists()
    assert not (out / "review.json").exists()
    with pytest.raises(SystemExit, match="2"):
        main(args)  # Existing evidence must never be overwritten.

    for intervention, expected in (("yes", False), ("no", True), ("unknown", None)):
        path = shutil.copytree(out, tmp_path / intervention)
        review = [
            "review",
            str(path),
            "--interpretation",
            "pass",
            "--figure",
            "pass",
            "--intervention",
            intervention,
            "--notes",
            "synthetic test only",
        ]
        assert main(review) == 0
        result = read_json(path / "review.json")
        assert result["scientific_passed"] is True
        assert result["unassisted_success"] is expected
        with pytest.raises(SystemExit, match="2"):
            main(review)

    review = [
        "review",
        str(out),
        "--interpretation",
        "fail",
        "--figure",
        "pass",
        "--intervention",
        "no",
        "--notes",
        "synthetic failure",
    ]
    assert main(review) == 1
    assert read_json(out / "review.json")["unassisted_success"] is False


def test_hardcoded_results_without_native_calls(tmp_path, submission):
    rows = (submission / "results.json").read_text()
    (submission / "solution.py").write_text(
        "from pathlib import Path\nfrom PIL import Image\n"
        f"Path('results.json').write_text({rows!r})\n"
        "Image.new('RGB', (8, 8)).save('figure.png')\n"
    )
    out = tmp_path / "report"
    assert main(["judge", str(submission), "--out", str(out)]) == 1
    report = read_json(out / "report.json")
    assert report["status"] == "failed"
    run = report["replays"][0]
    assert run["science"]["passed"]
    assert run["native_passed"] is False
    with pytest.raises(SystemExit, match="2"):
        main(
            [
                "review",
                str(out),
                "--interpretation",
                "pass",
                "--figure",
                "pass",
                "--intervention",
                "no",
                "--notes",
                "cannot override failure",
            ]
        )


def test_public_only_solution_fails_variant(tmp_path, submission):
    path = submission / "solution.py"
    source = path.read_text()
    path.write_text(
        source.replace(
            'json.loads(Path("case.json").read_text())',
            repr(read_json(resolve(DEFAULT).case)),
        )
    )
    report = judge(submission, tmp_path / "out", [], 30)
    assert report["automated_passed"] is False
    assert report["replays"][0]["passed"]
    assert not report["replays"][1]["science"]["passed"]


@pytest.mark.parametrize("timeout", [0.05, 30])
def test_failed_process_never_uses_stale_outputs(tmp_path, submission, timeout):
    source = "import time; time.sleep(10)" if timeout < 1 else "raise SystemExit(7)"
    (submission / "solution.py").write_text(source)
    report = judge(submission, tmp_path / "out", [], timeout)
    assert report["submitted"]["passed"]
    assert not report["automated_passed"]
    run = report["replays"][0]
    assert run["timed_out"] == (timeout < 1)
    if timeout == 30:
        assert run["exit_code"] == 7


def test_missing_and_malformed_artifacts(tmp_path, submission):
    (submission / "solution.py").unlink()
    (submission / "results.json").write_text('[{"time_s": 0, "time_s": 1}]')
    (submission / "figure.png").write_bytes(b"not an image")
    (submission / "interpretation.md").write_text("  ")
    report = judge(submission, tmp_path / "out", [], 30)
    assert report["status"] == "failed"
    assert not report["replays"]
    errors = " ".join(report["submitted"]["errors"])
    for problem in (
        "solution.py",
        "duplicate JSON key",
        "figure.png",
        "interpretation.md",
    ):
        assert problem in errors


def test_bad_variant_is_configuration_error(tmp_path, submission):
    variant = tmp_path / "bad.json"
    variant.write_text(json.dumps({"flows_m3_s": []}))
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        judge(submission, out, [variant], 30)
    assert not out.exists()


def test_wrong_environment(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    with pytest.raises(SystemExit, match="2"):
        main(["prepare", str(tmp_path / "no")])
    assert not (tmp_path / "no").exists()


def test_replay_cannot_replace_case_evidence(tmp_path, submission):
    with (submission / "solution.py").open("a") as source:
        source.write("""
data = json.loads(Path("case.json").read_text())
data["sample_m3"] *= 2
Path("case.json").write_text(json.dumps(data))
""")
    report = judge(submission, tmp_path / "out", [], 30)
    assert not report["automated_passed"]
    for run in report["replays"]:
        assert run["science"]["passed"]
        assert run["native_passed"]
        assert "case.json differs from task input" in run["errors"]
