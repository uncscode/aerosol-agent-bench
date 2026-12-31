"""Integration coverage for private T3 batches and public regression runs."""

import json
import shutil
import subprocess
import sys

import pytest

from aeroagentbench.__main__ import main
from aeroagentbench.catalog import ROOT, catalog
from aeroagentbench.evaluation import digest, read_json


def suite(root, command, *args):
    return main(["suite", command, str(root), *args])


def record(root, run, outcome="submitted", thread=None):
    return suite(root, "record", run, "--outcome", outcome, "--thread", thread or run)


def summary(root, capsys, expected=0):
    capsys.readouterr()
    assert suite(root, "summary") == expected
    return json.loads(capsys.readouterr().out)


def test_reproducible_plan_covers_catalog(tmp_path, capsys):
    root = tmp_path / "a"
    other = tmp_path / "b"
    for directory in (root, other):
        assert suite(directory, "prepare", "--seed", "42", "--repeat", "2") == 0

    def ids(directory):
        return [r["id"] for r in read_json(directory / "plan.json")["runs"]]

    assert {
        f"{family}-{i:02}"
        for family in ("dilution", "lognormal", "inference")
        for i in range(1, 9)
    } <= catalog().keys()
    assert ids(root) == ids(other)
    assert len(set(ids(root))) == 2 * len(catalog())
    assert summary(root, capsys)["counts"] == {"pending": 2 * len(catalog())}
    assert suite(root, "judge") == 0
    assert not list(root.glob("*/judgment"))
    for task in catalog().values():
        prompt = (root / f"{task.id}-r001" / "attempt" / "TASK.md").read_text()
        for path in (task.case, task.directory / "replay.json"):
            case = read_json(path)
            task.judge.validate_case(case)
            for fields in case.get("modes", [case]):
                assert all(key in prompt for key in fields)
    with pytest.raises(SystemExit):
        suite(root, "prepare")
    with pytest.raises(SystemExit):
        suite(tmp_path / "bad", "prepare", "--repeat", "0")


def test_mixed_batch_and_resume(tmp_path, capsys):
    root = tmp_path / "mixed"
    assert suite(root, "prepare", "--case", "inference-01", "--repeat", "5") == 0
    first, second, third, fourth, fifth = [
        entry["id"] for entry in read_json(root / "plan.json")["runs"]
    ]
    assert record(root, second, "no_submission") == 0
    assert record(root, third, "infra_error") == 0
    with pytest.raises(SystemExit):
        record(root, fourth, thread=second)
    assert record(root, fourth) == 0  # Empty submission is a failure.
    assert record(root, fifth) == 0
    (root / fifth / "attempt" / "solution.py").write_text("raise AssertionError()")

    attempt = root / first / "attempt"
    for name in ("solution.py", "interpretation.md"):
        shutil.copyfile(ROOT / "tests/fixtures/inference" / name, attempt / name)
    subprocess.run(
        [sys.executable, "-I", "solution.py"], cwd=attempt, check=True, timeout=30
    )
    assert record(root, first) == 0
    assert summary(root, capsys, 1)["counts"]["ready"] == 2
    assert suite(root, "judge") == 1
    assert summary(root, capsys, 1)["counts"] == {
        "needs_review": 1,
        "failed": 1,
        "invalid": 1,
        "infra_error": 1,
        "no_submission": 1,
    }
    assert not (root / fifth / "judgment").exists()
    result = root / first / "judgment"
    before = digest(result / "report.json")
    assert (
        main(
            [
                "review",
                str(result),
                "--figure",
                "pass",
                "--interpretation",
                "pass",
                "--intervention",
                "unknown",
                "--notes",
                "Synthetic review only.",
            ]
        )
        == 0
    )
    assert suite(root, "judge") == 1
    assert digest(result / "report.json") == before
    assert summary(root, capsys, 1)["counts"]["unknown_intervention"] == 1
    (result / "report.json").write_text((result / "report.json").read_text() + " ")
    assert summary(root, capsys, 1)["counts"]["invalid"] == 2


def test_public_smoke_exercises_each_judge(tmp_path, capsys):
    root = tmp_path / "smoke"
    assert (
        suite(
            root,
            "smoke",
            "--case",
            "dilution-07",
            "--case",
            "lognormal-06",
            "--case",
            "inference-01",
        )
        == 0
    )
    result = summary(root, capsys)
    assert result["kind"] == "smoke"
    assert result["counts"] == {"needs_review": 3}
    for row in result["runs"]:
        report = read_json(root / row["id"] / "judgment/report.json")
        assert len(report["replays"]) == 2
        assert report["case_id"] == row["case_id"]
        assert report["automated_passed"]
    with pytest.raises(SystemExit):
        record(root, result["runs"][0]["id"])


def test_complementary_replays():
    from aeroagentbench.evaluation import replay_input

    for task in catalog().values():
        base = read_json(task.case)
        other = read_json(replay_input(task))
        if task.family == "inference":
            assert set(base) != set(other)
        elif task.family == "lognormal":
            assert len(base["modes"]) != len(other["modes"])
        else:
            assert base["times_s"] != other["times_s"]


def test_metadata_and_environment_change(tmp_path, capsys, monkeypatch):
    root = tmp_path / "a"
    assert suite(root, "prepare", "--case", "dilution-01", "--repeat", "3") == 0
    first, second, third = [
        entry["id"] for entry in read_json(root / "plan.json")["runs"]
    ]
    (root / third / "run.json").write_text("{")
    for run in (first, second):
        assert record(root, run) == 0
    assert suite(root, "judge") == 1
    assert summary(root, capsys, 1)["counts"] == {"failed": 2, "invalid": 1}
    # Identical empty submissions still have different T3 identities.
    first_report = root / first / "judgment/report.json"
    second_report = root / second / "judgment/report.json"
    shutil.copyfile(first_report, second_report)
    assert summary(root, capsys, 1)["counts"] == {"failed": 1, "invalid": 2}
    metadata = root / first / "run.json"
    metadata.write_text(json.dumps(read_json(metadata) | {"thread": "different"}))
    assert summary(root, capsys, 1)["counts"] == {"invalid": 3}
    monkeypatch.setattr("aeroagentbench.suite.environment", dict)
    with pytest.raises(SystemExit, match="2"):
        suite(root, "judge")


def test_failed_fixture_allows_other_jobs(tmp_path, capsys, monkeypatch):
    root = tmp_path / "smoke"
    real_run = subprocess.run

    def broken(command, **kwargs):
        if "dilution-01" in str(kwargs["cwd"]):
            raise subprocess.TimeoutExpired(command, 30)
        return real_run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", broken)
    assert suite(root, "smoke", "--case", "dilution-01", "--case", "inference-02") == 1
    assert summary(root, capsys, 1)["counts"] == {"needs_review": 1, "fixture_error": 1}
