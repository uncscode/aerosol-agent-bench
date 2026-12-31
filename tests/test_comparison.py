"""Public fixtures only. Optional package installs are exercised by qualify."""

import math
from copy import deepcopy
from datetime import UTC, datetime, timedelta

import pytest
from scipy.optimize import minimize_scalar

from aeroagentbench.evaluation import read_json, write_json
from comparison import activation, coating, pilot
from reports.activation import render
from studies import TARGETS


@pytest.mark.parametrize(
    ("dry", "kappa"), [(25, 0.035), (55, 0.85), (200, 0.02), (220, 0.85)]
)
def test_peak_against_direct_maximum(dry, kappa):
    def negative(x):
        v = x**3 - 1
        return -(v / (v + kappa) * math.exp(activation.A * 1e9 / (dry * x)) - 1) * 100

    fit = minimize_scalar(negative, bounds=(1, 100), method="bounded")
    wet, pct = activation.critical(dry, kappa)
    assert fit.success and wet == pytest.approx(dry * fit.x, rel=1e-5)
    assert pct == pytest.approx(-fit.fun, rel=1e-8)


def test_native_evidence_needs_correct_inputs_and_return_values():
    data, truth = activation.packet(123)
    study = data["studies"]["01"]
    row = truth["01"]
    calls = [
        ["particula", item["dry_nm"], item["kappa"], s, w]
        for item, s, w in zip(
            study["bins"], row["critical_pct"], row["wet_nm"], strict=True
        )
    ]
    assert pilot.numeric(row, row, study, "particula", calls) == (4, 2)
    assert pilot.numeric(row, row, study, "pyrcel", calls) == (4, 0)
    calls[0][1] *= 2
    calls[1][3] *= 100
    calls[2][4] *= 0.5
    assert pilot.numeric(row, row, study, "particula", calls) == (4, 0)
    assert pilot.numeric(
        {"critical_pct": [True] * 3}, row, study, "particula", calls
    ) == (0, 0)
    item = study["bins"][0]
    points = [
        ["pypartmc", item["dry_nm"], item["kappa"], 1, None],
        ["pypartmc", item["dry_nm"], item["kappa"], None, 100],
    ]
    assert not activation.evidence(points[:1], "pypartmc", item, 1, 100)
    assert activation.evidence(points, "pypartmc", item, 1, 100)


def test_coating_volume_and_forecast_consistency():
    assert coating.coated(100, 0.3, 0, 7) == {"dry_nm": 200, "kappa": 0.0375}
    data, truth = coating.packet(123, 4)
    other, answers = coating.packet(123, 1)
    assert other != data and answers == truth
    study = data["studies"]["01"]
    row = truth["01"]
    assert coating.numeric(row, row, study, "open", []) == (4, 0)
    wrong = deepcopy(row)
    wrong["thin_nm"][0] /= 2
    assert coating.numeric(wrong, row, study, "open", [])[0] == pytest.approx(4 * 5 / 6)
    wrong["coat"] = False
    assert not coating.valid(wrong)
    alternate = deepcopy(row)
    alternate["thin_pct"][0] *= 2
    assert 3 < coating.numeric(row, alternate, study, "open", [])[0] < 4


def record(root, arm, seconds=90):
    t = datetime(2026, 1, 1, tzinfo=UTC)
    write_json(
        root / f"{arm}.json",
        {
            "thread": arm,
            "model": TARGETS["astra"],
            "provider": "codex-t3",
            "executedModel": TARGETS["astra"],
            "outcome": "completed",
            "elapsed_s": seconds,
            "startedAt": t.isoformat(),
            "completedAt": (t + timedelta(seconds=seconds)).isoformat(),
        },
    )


@pytest.mark.parametrize("level", [None, 4])
def test_comparison_pipeline(tmp_path, monkeypatch, level):
    root = tmp_path / "run"
    monkeypatch.setattr(pilot, "version", lambda: {"public": True})
    monkeypatch.setattr(pilot, "qualify", lambda: None)
    pilot.prepare(root, 123, level)
    seeds = read_json(root / "plan.json")["seeds"]
    packets = [pilot.sample(seed, level) for seed in seeds]

    def replay(folder, script):
        case = read_json(folder / "case.json")
        results = next(row for data, row in packets if data == case)
        write_json(folder / "results.json", results)
        write_json(folder / "events.json", [])
        write_json(
            folder / "imports.json",
            ["particula"] if folder.parent.name == "general" else [],
        )

    monkeypatch.setattr(pilot, "launch", replay)
    for arm in pilot.ARMS:
        record(root, arm, 601 if arm == "pysdm" else 90)
        folder = root / arm
        assert read_json(folder / "case.json") == packets[0][0]
        (folder / "solution.py").write_text("# public example")
        (folder / "report.md").write_text("Test Particula with Astra")
        write_json(folder / "results.json", packets[0][1])
        pilot.grade(root, arm)
    pilot.blind(root)
    papers = read_json(root / "key.json")
    assert len(papers) == 4
    for paper in papers:
        assert "Particula" not in (root / "blind" / paper / "report.md").read_text()
    for label, score in [("panel-a", 0.75), ("panel-b", 1)]:
        record(root, label)
        write_json(
            root / label / "ratings.json",
            {
                paper: {k: [score, "review evidence"] for k in pilot.IDS}
                for paper in papers
            },
        )
    result = pilot.summarize(root)
    runs = {r["condition"]: r for r in result["runs"]}
    assert runs["PySDM"]["status"] == "timeout"
    assert runs["General Python"]["status"] == "failed"
    assert runs["General Python"]["cases"][0]["common"] == 0
    assert runs["Open choice"]["cases"][0]["total"] is None
    assert runs["Particula"]["cases"][0]["total"] == 7.75
    assert runs["Particula"]["cases"][0]["package"] == 0
    html = render(result)
    assert "N/A" in html and "7.75" in html and "timeout" in html
    with pytest.raises(ValueError):
        render({"runs": result["runs"][:-1]})
    (root / "open" / "solution.py").write_text("changed")
    with pytest.raises(ValueError, match="Changed evidence"):
        pilot.summarize(root)


def test_likelihood_audit_matches_noiseless_input():
    from reports.activation import best_fit, optimum

    packet, truth = coating.packet(123, 4)
    study = packet["studies"]["01"]
    row = truth["01"]
    for label, f in (("initial", 0), ("sample", study["sample"])):
        study[label + "_pct"] = [
            s for _, s in coating.predict(study, row["core"], row["coat"], f)
        ]
    best = optimum(study)
    assert best == pytest.approx(0)
    assert best_fit(study, row, best)
    wrong = deepcopy(row)
    wrong["core"][0] = coating.CORE[
        (coating.CORE.index(row["core"][0]) + 1) % len(coating.CORE)
    ]
    assert not best_fit(study, wrong, best)
