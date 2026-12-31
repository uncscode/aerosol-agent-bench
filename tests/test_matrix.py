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


def test_method_audit_requires_replay_and_excludes_unverified_credits():
    from problems.methods import categories, classify

    row = {"review": True, "calls": []}
    assert classify(row, ["hand", "SciPy only"]) == "hand"
    for method in ("direct", "extension"):
        with pytest.raises(ValueError, match="native returns"):
            classify(row, [method, "Self-report"])
        assert (
            classify({**row, "calls": ["package.kernel"]}, [method, "Verified flow"])
            == method
        )
    assert classify({"review": False}, None) == "unverified"
    result = categories(
        [{"method": "hand", "score": 4}, {"method": "extension", "score": 8}]
    )
    assert result["hand"] == {"n": 1, "score": 4}
    assert result["direct"] == {"n": 0, "score": None}


def test_si_units_in_every_public_packet():
    for key in catalog.IDS:
        item, _ = catalog.assignment(key, 123)
        assert not re.search(
            r"_um|_nm|_cm3|_pct|_ppb|µm|µg|cm⁻|cm³|\bnm\b|\bppb\b|\bpercent\b|\bper mil\b|_mg_|_g_|\bfg\b|°C",
            str(item),
            re.IGNORECASE,
        )


def test_all_600_scores_and_review_bindings(tmp_path, monkeypatch):
    from reports.matrix import render

    root = tmp_path / "matrix"
    monkeypatch.setattr(session, "qualify", lambda: None)
    monkeypatch.setattr(session, "fingerprints", dict)
    session.prepare(root, 456)
    runs = session.plan(root)

    def record(name, model):
        write_json(
            root / f"{name}.json",
            {
                "thread": name,
                "provider": "codex-t3" if model == "astra" else "opencode",
                "model": TARGETS[model],
                "executedModel": None,
                "elapsed_s": 90,
                "startedAt": "2026-01-01T00:00:00Z",
                "completedAt": "2026-01-01T00:01:30Z",
                "outcome": "completed",
            },
        )

    def replay(path, folder, data):
        run = runs[folder.name]
        return catalog.packet(run, int(path.name))[1], {"imports": [], "calls": {}}

    monkeypatch.setattr(session, "replay", replay)
    for name, run in runs.items():
        folder = root / name
        record(name, run["model"])
        write_json(folder / "results.json", catalog.packet(run, 0)[1])
        write_json(
            folder / "report.json", {k: "secret report" for k in run["problems"]}
        )
        (folder / "solution.py").write_text("pass")
        session.grade(root, name)
        write_json(
            root / "grades" / name / "methods.json",
            {k: ["hand", "public example"] for k in run["problems"]},
        )
    for block in "12345":
        session.blind(root, block)
        papers = read_json(root / f"review-{block}" / "papers.json")
        assert len(papers) == 120
        for j in "ab":
            panel = f"panel-{block}-{j}"
            record(panel, "astra")
            write_json(
                root / panel / "ratings.json", {p: [1, "complete"] for p in papers}
            )
    records = session.summary(root)
    assert len(records) == 600 and all(r["score"] == 10 for r in records)
    html = render(records)
    assert "secret report" not in html and "Handwritten physics" in html
    with pytest.raises(ValueError):
        render(records[:-1])
    (root / "grades" / "astra-open-1" / "methods.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed grades"):
        session.summary(root)
