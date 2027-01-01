"""Public end-to-end tests for the noisy chamber protocol."""

from math import exp

import pytest

from aeroagentbench.evaluation import read_json, write_json
from problems import calibrate, catalog, inference, session
from reports.recoverability import audit
from studies import TARGETS


def test_power_start_and_frozen_policy():
    assert calibrate.evaluate([])["sigma"] == 0.18
    for score in [4.5, 5.5]:
        assert calibrate.decision(0.18, score, {0.18}) == ("freeze", 0.18)
    assert calibrate.decision(0.18, 5.51, {0.18}) == ("continue", 0.25)
    assert calibrate.decision(0.18, 4.49, {0.18}) == ("continue", 0.13)
    assert calibrate.decision(0.25, 4, {0.18, 0.25}) == ("bracket", None)
    assert calibrate.decision(1.0, 7, {1.0}) == ("limit", None)


def test_same_packets_and_vars_across_all_arms():
    runs = catalog.matrix(871, multistep=True, astra_only=True, sigma=0.18)
    assert len(runs) == 30
    for block in "12345":
        group = [run for run in runs.values() if run["block"] == block]
        for i in [0, 1]:
            rows, truth = catalog.packet(group[0], i)
            assert all(catalog.packet(run, i) == (rows, truth) for run in group[1:])
            for k, case in rows.items():
                assert case["outputs"] == sorted(truth[k])
                assert case["inputs"]["chamber"]["sigma"] == 0.18
                assert not inference.LATENT.intersection(case["inputs"]["chamber"])
    with pytest.raises(ValueError):
        catalog.matrix(871, calibration=True)
    with pytest.raises(ValueError):
        catalog.matrix(871, sigma=0.18)
    with pytest.raises(ValueError):
        catalog.matrix(871, multistep=True, astra_only=True, sigma=0.19)


def test_realized_pair_and_prediction_credit():
    truth = dict.fromkeys(inference.PREDICTIONS, 1e-9)
    truth.update(pair_code=5, mass=3)
    a = {**truth, "pair_code": 6, "control_n_m3": 1e-9 * exp(0.10)}
    c = {**truth, "treated_n_m3": 0}
    result, stages = inference.components(a, c, truth, truth)
    assert stages["pair"] == 0.5 and stages["deterministic"] == 1
    assert stages["forecast"] == pytest.approx((6 + exp(-1)) / 8)
    assert result == pytest.approx(2 + 4.5 * (6 + exp(-1)) / 8)
    assert inference.components({}, {}, truth, truth)[0] == 0
    assert inference.skill(-1, 1) == 0


@pytest.mark.parametrize("execute", [True, False])
def test_calibration_to_panel(tmp_path, monkeypatch, execute):
    root = tmp_path / "chamber"
    monkeypatch.setattr(session, "qualify", lambda: None)
    monkeypatch.setattr(session, "fingerprints", dict)
    session.prepare(
        root, 91, astra_only=True, multistep=True, sigma=0.18, calibration=True
    )
    runs = session.plan(root)
    assert list(runs) == ["astra-open-1", "astra-open-2"]
    assert len(set().union(*(run["problems"] for run in runs.values()))) == 20

    def record(name):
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

    for name, run in runs.items():
        record(name)
        folder = root / name
        prompt = (folder / "TASK.md").read_text()
        assert "No speed bonus" in prompt and "four forecasts" in prompt
        assert "speed for fully" not in prompt
        answers = catalog.packet(run, 0)[1]
        (folder / "solution.py").write_text("pass")
        write_json(folder / "results.json", answers)
        write_json(folder / "report.json", {k: "a report" for k in answers})

        def replay(path, folder, data, run=run):
            path.mkdir()
            (path / "solution.py").write_bytes((folder / "solution.py").read_bytes())
            answers = catalog.packet(run, int(path.name))[1]
            events = {"imports": [], "calls": {}}
            write_json(path / "results.json", answers)
            write_json(path / "events.json", events)
            write_json(path / "case.json", data)
            return answers, events

        monkeypatch.setattr(session, "replay", replay)
        session.grade(root, name, execute=execute)
        write_json(
            session.grade_path(root, name).with_name("methods.json"),
            {k: ["hand", "fixture"] for k in answers},
        )
        b = run["block"]
        session.blind(root, b)
        papers = read_json(root / f"review-{b}" / "papers.json")
        for j in "ab":
            panel = f"panel-{b}-{j}"
            record(panel)
            write_json(
                root / panel / "ratings.json", {k: [1.0, "evidence"] for k in papers}
            )
    values = session.summary(root)
    if not execute:
        assert all(r["score"] == 5.25 and not r["replay"] for r in values)
        result = calibrate.evaluate([root])
        assert result["action"] == "inspect incomplete sessions"
        assert result["sigma"] is None
        return
    assert len(values) == 20 and all(
        r["score"] == 10 and not r["speed"] for r in values
    )
    result = calibrate.evaluate([root])
    assert result["action"] == "continue" and result["sigma"] == 0.25
    assert result["rounds"][0]["reviews"] == 40
    report = audit(root)
    assert report["noiseless_verified"] == report["distinct_chambers"] == 40
    assert sum(report["truth_rank_counts"].values()) == 40
    assert report["truth_rank_counts"][1] <= report["truth_in_95pct_set"] <= 40
    assert set(report["attempt_choices"]) == {"best_and_true", "other_and_true"}
    with pytest.raises(ValueError):
        calibrate.evaluate([root, root])
    for i in ("0", "1"):
        target = root / "grades" / name / i / "results.json"
        target.rename(target.with_suffix(".bak"))
        held = calibrate.evaluate([root])
        assert held["action"] == "inspect incomplete sessions" and held["sigma"] is None
        target.with_suffix(".bak").rename(target)
    (root / "review-2" / "READ.md").write_text("changed")
    with pytest.raises(ValueError, match="rubric"):
        session.summary(root)
