"""Public synthetic exercises of the fully crossed plan and both replays."""

import json
import re

import pytest

from aeroagentbench.evaluation import read_json, write_json
from comparison.pilot import ARMS
from problems import catalog, session
from problems.verify import close
from studies import TARGETS


def test_every_problem_crossed_with_every_condition_and_model():
    runs = catalog.matrix(18)
    assert len(runs) == 60
    for arm in ARMS:
        for model in TARGETS:
            group = [
                r for r in runs.values() if r["arm"] == arm and r["model"] == model
            ]
            keys = [k for run in group for k in run["problems"]]
            assert sorted(keys) == list(catalog.IDS)
            for run in group:
                assert (
                    run["problems"] == runs[f"astra-general-{run['block']}"]["problems"]
                )


def test_fifty_different_problems_without_an_assigned_package_in_the_prompt():
    titles = set()
    for key in catalog.IDS:
        item, truth = catalog.assignment(key, 13)
        fresh, other = catalog.assignment(key, 291)
        titles.add(item["title"])
        assert sorted(truth) == item["outputs"] == sorted(other)
        assert len(truth) >= 2 and item["inputs"] != fresh["inputs"] and truth != other
        assert not re.search(
            r"\b(particula|pyrcel|pysdm|pypartmc)\b", item["question"], re.IGNORECASE
        )
        json.dumps([item, truth], allow_nan=False)
        assert all(close(v, v) for v in truth.values())
    assert len(titles) == 50


def test_export_and_grading(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "qualify", lambda: None)
    monkeypatch.setattr(session, "fingerprints", dict)
    root = tmp_path / "matrix"
    session.prepare(root, 1234)
    runs = session.plan(root)
    for block in "12345":
        assert (
            len(
                {
                    (root / k / "case.json").read_bytes()
                    for k, r in runs.items()
                    if r["block"] == block
                }
            )
            == 1
        )
    name = "astra-general-1"
    folder = root / name
    answers = catalog.packet(runs[name], 0)[1]
    write_json(folder / "results.json", answers)
    write_json(folder / "report.json", {k: "proof" for k in answers})
    (folder / "solution.py").write_text("pass")
    write_json(
        root / f"{name}.json",
        {
            "thread": "example",
            "provider": "codex-t3",
            "model": TARGETS["astra"],
            "executedModel": TARGETS["astra"],
            "elapsed_s": 62,
            "startedAt": "2026-01-01T00:00:00Z",
            "completedAt": "2026-01-01T00:01:02Z",
            "outcome": "completed",
        },
    )

    def replay(path, folder, data):
        idx = int(path.name)
        assert data == catalog.packet(runs[name], idx)[0]
        return catalog.packet(runs[name], idx)[1], {"imports": [], "calls": {}}

    monkeypatch.setattr(session, "replay", replay)
    session.grade(root, name)
    cases = read_json(session.grade_path(root, name))["cases"]
    assert all(
        c["science"] == 4 and c["efficiency"] == 1 and c["reproducibility"]
        for c in cases.values()
    )
    with pytest.raises(FileExistsError):
        session.grade(root, name)


def test_missing_and_invalid_answers():
    assert session.accuracy({"x": True, "y": 2}, {"x": 1, "y": 2}) == 0.5
    assert not session.complete({"x": float("nan")}, {"x": 1})
    assert session.accuracy([], {"x": 1}) == 0
