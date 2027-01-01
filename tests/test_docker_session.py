"""Public matrix fixtures with simulated Docker images and executions."""

import json
import runpy
import sys

import pytest

from aeroagentbench.evaluation import digest, read_json, write_json
from comparison.pilot import ARMS
from isolation import images, runtime
from problems import catalog, session
from studies import TARGETS


@pytest.fixture
def pins(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected host qualification, host replay or real container")

    for name in ("version", "qualify", "replay"):
        monkeypatch.setattr(session, name, unexpected)
    monkeypatch.setattr(runtime, "replay", unexpected)
    monkeypatch.setattr(runtime, "execute", unexpected)
    pins = {arm: f"sha256:{i:064x}" for i, arm in enumerate(ARMS)}
    monkeypatch.setattr(images, "resolve", pins.__getitem__)
    return pins


def test_cli_pins_arm_images_and_exports_container_paths(tmp_path, monkeypatch, pins):
    root = tmp_path / "matrix"
    argv = ["problems", str(root), "prepare", "5", "--docker", "--astra-only"]
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_module("problems", run_name="__main__")
    cfg = read_json(root / "plan.json")
    assert cfg["images"] == pins and cfg["options"]["docker"] is True
    assert "overlay" not in cfg["version"]
    assert cfg["version"]["base"]["python"] == sys.executable
    for name, run in session.plan(root).items():
        assert run["image"] == pins[run["arm"]]
        folder = root / name
        brief = (folder / "TASK.md").read_text()
        assert "cd /work" in brief and " ".join(runtime.RUN) in brief
        assert "/usr/local/lib/python3.12/site-packages" in brief
        for token in (str(root), str(session.ROOT), "dev-run", "venv"):
            assert token not in brief
        assert read_json(folder / "case.json") == catalog.packet(run, 0)[0]

    monkeypatch.setattr(sys, "argv", ["problems", str(root), "summary", "--docker"])
    with pytest.raises(SystemExit, match="2"):
        runpy.run_module("problems", run_name="__main__")
    pins["open"] = "sha256:" + "f" * 64
    with pytest.raises(ValueError, match="Changed Docker images"):
        session.plan(root)


@pytest.fixture
def study(tmp_path, pins):
    root = tmp_path / "study"
    session.prepare(
        root,
        42,
        astra_only=True,
        multistep=True,
        sigma=0.18,
        calibration=True,
        docker=True,
    )
    assert read_json(root / "plan.json")["images"] == {"open": pins["open"]}
    return root


def test_missing_image_prevents_preparation(tmp_path, monkeypatch, pins):
    def absent(arm):
        raise ValueError("Missing image")

    monkeypatch.setattr(images, "resolve", absent)
    root = tmp_path / "study"
    with pytest.raises(ValueError, match="Missing image"):
        session.prepare(root, 2, docker=True)
    assert not root.exists()


def test_plan_rejects_downgrade_or_changed_environment(study):
    path = study / "plan.json"
    original = path.read_text()
    for section, key in (
        ("options", "docker"),
        ("runs", "astra-open-1"),
        ("version", "base"),
        ("version", "suite"),
    ):
        cfg = json.loads(original)
        del cfg[section][key]
        path.write_text(json.dumps(cfg))
        with pytest.raises(ValueError):
            session.plan(study)
    cfg = json.loads(original)
    del cfg["images"]
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        session.plan(study)
    del cfg["options"]["docker"]
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        session.plan(study)


def record(root, name):
    write_json(
        root / f"{name}.json",
        {
            "thread": name,
            "model": TARGETS["astra"],
            "provider": "codex-t3",
            "executedModel": TARGETS["astra"],
            "outcome": "completed",
            "startedAt": "2026-01-01T00:00:00Z",
            "completedAt": "2026-01-01T00:01:10Z",
            "elapsed_s": 70,
        },
    )


def submit(root, monkeypatch, name, run):
    folder = root / name
    record(root, name)
    answers = catalog.packet(run, 0)[1]
    (folder / "solution.py").write_text("pass")
    write_json(folder / "report.json", {key: "a report" for key in answers})

    def execute(image, path, **kwargs):
        assert path == folder and image == run["image"]
        write_json(path / "results.json", answers)

    monkeypatch.setattr(runtime, "execute", execute)
    runtime.submit(run["image"], folder, harness="host-t3")


@pytest.mark.parametrize(
    "field",
    ["image", "backend", "harness", "case", "solution", "results", "report", "missing"],
)
def test_execution_receipt_required_before_replay(study, monkeypatch, field):
    name, run = next(iter(session.plan(study).items()))
    submit(study, monkeypatch, name, run)
    path = study / name / "execution.json"
    if field == "missing":
        path.unlink()
    else:
        path.write_text(json.dumps({**read_json(path), field: "changed"}))
    session.grade(study, name)
    grade = read_json(session.grade_path(study, name))
    assert grade["status"] == "failed" and grade["errors"]
    assert not any(case["science"] for case in grade["cases"].values())


def test_pinned_replays_and_sealed_panel(study, monkeypatch):
    runs = session.plan(study)
    calls = []

    def replay(image, path, folder, data):
        run = runs[folder.name]
        assert image == run["image"]
        expected, truth = catalog.packet(run, int(path.name))
        assert data == expected
        calls.append((folder.name, path.name))
        return truth, {"imports": [], "calls": {}}

    monkeypatch.setattr(runtime, "replay", replay)
    for name, run in runs.items():
        submit(study, monkeypatch, name, run)
        session.grade(study, name)
        path = session.grade_path(study, name)
        grade = read_json(path)
        assert grade["image"] == run["image"]
        assert grade["files"]["execution.json"] == digest(
            study / name / "execution.json"
        )
        write_json(
            path.with_name("methods.json"),
            {k: ["hand", "fixture"] for k in run["problems"]},
        )
        block = run["block"]
        session.blind(study, block)
        papers = read_json(study / f"review-{block}" / "papers.json")
        for judge in "ab":
            panel = f"panel-{block}-{judge}"
            record(study, panel)
            write_json(
                study / panel / "ratings.json", {p: [1, "fixture"] for p in papers}
            )
    assert calls == [(name, i) for name in runs for i in "01"]
    rows = session.summary(study)
    assert len(rows) == 20 and all(r["score"] == 10 for r in rows)
    (study / name / "execution.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed evidence"):
        session.summary(study)


def test_infrastructure_failure_allows_retry_of_same_submission(study, monkeypatch):
    name, run = next(iter(session.plan(study).items()))
    submit(study, monkeypatch, name, run)

    def offline(*args):
        raise RuntimeError("Cannot start container")

    monkeypatch.setattr(runtime, "replay", offline)
    with pytest.raises(RuntimeError, match="Cannot start container"):
        session.grade(study, name)
    assert not session.grade_path(study, name).parent.exists()
    monkeypatch.setattr(
        runtime, "replay", lambda *args: ({}, {"calls": {}, "imports": []})
    )
    session.grade(study, name)
    assert session.bound_grade(study, name, run)["status"] == "scored"
