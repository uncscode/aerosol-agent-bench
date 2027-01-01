"""Multistep plan, cross-condition matching and stage diagnostics."""

import json
import re

import pytest

from aeroagentbench.evaluation import read_json, write_json
from problems import catalog, session
from problems.verify import close
from studies import TARGETS


def test_multistep_covers_every_problem_with_two_distinct_packets():
    for key in catalog.IDS:
        stages = []
        for seed in (123, 987):
            baseline, original = catalog.assignment(key, seed)
            case, truth = catalog.assignment(key, seed, multistep=True)
            extra = case["followup_outputs"]
            assert len(extra) >= 3
            assert not (set(extra) & set(original))
            assert set(case["outputs"]) == set(truth) == set(extra) | set(original)
            assert all(truth[k] == v for k, v in original.items())
            assert {
                k: v for k, v in case["inputs"].items() if k != "followup"
            } == baseline["inputs"]
            assert case["inputs"]["followup"]
            assert case["question"].startswith(baseline["question"])
            assert not re.search(
                r"\b(?:particula|pyrcel|pysdm|pypartmc)\b",
                case["question"],
                re.IGNORECASE,
            )
            assert not re.search(
                r"_um\b|_nm\b|_cm3\b|_pct\b|_ppb\b|µm|µg|cm⁻|cm³|\bnm\b|\bppb\b|°C",
                str(case),
                re.IGNORECASE,
            )
            assert all(close(v, v) for v in truth.values())
            json.dumps([case, truth], allow_nan=False)
            stages.append({field: truth[field] for field in extra})
        assert stages[0].keys() == stages[1].keys() and stages[0] != stages[1]


def test_wrong_followup_cannot_earn_full_credit(tmp_path, monkeypatch):
    root = tmp_path / "advanced"
    monkeypatch.setattr(session, "qualify", lambda: None)
    monkeypatch.setattr(session, "fingerprints", dict)
    session.prepare(root, 987, astra_only=True, multistep=True)
    runs = session.plan(root)
    assert len(runs) == 30 and all(run["model"] == "astra" for run in runs.values())
    name = "astra-open-1"
    folder = root / name
    run = runs[name]
    assert "linked follow-up" in (folder / "TASK.md").read_text()
    for i in [0, 1]:
        target = catalog.packet(run, i)
        for other in runs.values():
            if other["block"] == "1":
                assert catalog.packet(other, i) == target

    def solve(i):
        tasks, results = catalog.packet(run, i)
        for key, row in results.items():
            for field in tasks[key]["followup_outputs"]:
                row[field] = 1e50
        return results

    write_json(
        root / (name + ".json"),
        {
            "thread": "fixture",
            "model": TARGETS["astra"],
            "provider": "codex-t3",
            "executedModel": None,
            "outcome": "completed",
            "elapsed_s": 70,
            "startedAt": "2026-01-01T00:00:00Z",
            "completedAt": "2026-01-01T00:01:10Z",
        },
    )
    (folder / "solution.py").write_text("pass")
    write_json(folder / "results.json", solve(0))
    write_json(folder / "report.json", {})
    monkeypatch.setattr(
        session,
        "replay",
        lambda path, folder, data: (solve(int(path.name)), {"imports": []}),
    )
    session.grade(root, name)
    for grade in read_json(session.grade_path(root, name))["cases"].values():
        assert grade["stages"] == {"baseline": 1, "followup": 0}
        assert 0 < grade["science"] < 4 and grade["efficiency"] == 0
    path = root / "plan.json"
    cfg = read_json(path)
    cfg["options"]["multistep"] = False
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="Study changed"):
        session.plan(root)
