"""Public fixtures only. Optional package installs are exercised by qualify."""

import math
import re
from copy import deepcopy
from datetime import UTC, datetime, timedelta

import pytest
from scipy.optimize import minimize_scalar

from aeroagentbench.evaluation import digest, read_json, write_json
from comparison import activation, coating, pilot
from reports.activation import render
from studies import TARGETS


@pytest.mark.parametrize(
    ("dry", "kappa"), [(25e-9, 0.035), (55e-9, 0.85), (200e-9, 0.02), (220e-9, 0.85)]
)
def test_peak_against_direct_maximum(dry, kappa):
    def negative(x):
        v = x**3 - 1
        return -(v / (v + kappa) * math.exp(activation.A / (dry * x)) - 1)

    fit = minimize_scalar(negative, bounds=(1, 100), method="bounded")
    wet, supersaturation = activation.critical(dry, kappa)
    assert fit.success and wet == pytest.approx(dry * fit.x, rel=1e-5, abs=0)
    assert supersaturation == pytest.approx(-fit.fun, rel=1e-8)


def test_forward_si_packet_and_scoring():
    data, truth = activation.packet(123)
    study = data["studies"]["01"]
    row = truth["01"]
    assert [b["dry_m"] for b in study["bins"]] == pytest.approx([26e-9, 109e-9, 138e-9])
    assert [b["number_m3"] for b in study["bins"]] == [228e6, 595e6, 826e6]
    assert study["ambient_supersaturation"] == pytest.approx(
        [0.00276913958, 0.00954833098]
    )
    assert row["eligible_m3"] == [595e6, 1421e6]
    wrong = deepcopy(row)
    wrong["eligible_m3"][0] += 1
    assert pilot.numeric(wrong, row, study, "open", []) == (3.5, 0)
    for field, factor in (
        ("eligible_m3", 1e-6),
        ("wet_m", 1e9),
        ("critical_supersaturation", 100),
    ):
        wrong[field] = [x * factor for x in row[field]]
    assert pilot.numeric(wrong, row, study, "open", []) == (0, 0)


@pytest.mark.parametrize("level", [None, 4])
def test_prompt_uses_si_fields(level):
    prompt = (pilot.HERE / ("coating.md" if level else "task.md")).read_text()
    fields = coating.FIELDS if level else pilot.FIELDS
    assert all(field in prompt for field in (*fields, "dry_m", "S − 1"))
    assert not re.search(r"_nm|\bnm\b|cm[³3]|_pct|percent|%", prompt)


def test_native_evidence_needs_correct_inputs_and_return_values():
    data, truth = activation.packet(123)
    study = data["studies"]["01"]
    row = truth["01"]
    calls = [
        ["particula", item["dry_m"], item["kappa"], s, w]
        for item, s, w in zip(
            study["bins"], row["critical_supersaturation"], row["wet_m"], strict=True
        )
    ]
    assert pilot.numeric(row, row, study, "particula", calls) == (4, 2)
    assert pilot.numeric(row, row, study, "pyrcel", calls) == (4, 0)
    calls[0][1] *= 2
    calls[1][3] *= 100
    calls[2][4] *= 0.5
    assert pilot.numeric(row, row, study, "particula", calls) == (4, 0)
    assert pilot.numeric(
        {"critical_supersaturation": [True] * 3}, row, study, "particula", calls
    ) == (0, 0)
    item = study["bins"][0]
    s, wet = row["critical_supersaturation"][0], row["wet_m"][0]
    points = [
        ["pypartmc", item["dry_m"], item["kappa"], s, None],
        ["pypartmc", item["dry_m"], item["kappa"], None, wet],
    ]
    assert not activation.evidence(points[:1], "pypartmc", item, s, wet)
    assert activation.evidence(points, "pypartmc", item, s, wet)


def test_coating_volume_and_forecast_consistency():
    assert coating.coated(100e-9, 0.3, 0, 7) == {"dry_m": 200e-9, "kappa": 0.0375}
    data, truth = coating.packet(123, 4)
    other, answers = coating.packet(123, 1)
    assert other != data and answers == truth
    study = data["studies"]["01"]
    row = truth["01"]
    assert study["dry_m"] == pytest.approx([26e-9, 77e-9, 125e-9])
    assert study["initial_supersaturation"][0] == pytest.approx(0.00778369818)
    assert study["sample_supersaturation"][0] == pytest.approx(0.00977942049)
    assert row["thin_supersaturation"][0] == pytest.approx(0.0108495171)
    assert row["thick_wet_m"][0] == pytest.approx(1.46800731e-7)
    assert coating.numeric(row, row, study, "open", []) == (4, 0)
    calls = []
    for name in ("thin", "thick"):
        for i, dry in enumerate(study["dry_m"]):
            item = coating.coated(dry, row["core"][i], row["coat"], study[name])
            calls.append(
                [
                    "pyrcel",
                    item["dry_m"],
                    item["kappa"],
                    row[name + "_supersaturation"][i],
                    row[name + "_wet_m"][i],
                ]
            )
    assert coating.numeric(row, row, study, "pyrcel", calls) == (4, 2)
    wrong = deepcopy(row)
    wrong["thin_wet_m"][0] /= 2
    assert coating.numeric(wrong, row, study, "open", [])[0] == pytest.approx(4 * 5 / 6)
    wrong["coat"] = False
    assert not coating.valid(wrong)
    alternate = deepcopy(row)
    alternate["thin_supersaturation"][0] *= 2
    assert 3 < coating.numeric(row, alternate, study, "open", [])[0] < 4


def record(root, arm, seconds=90, outcome="completed"):
    t = datetime(2026, 1, 1, tzinfo=UTC)
    write_json(
        root / f"{arm}.json",
        {
            "thread": arm,
            "model": TARGETS["astra"],
            "provider": "codex-t3",
            "executedModel": TARGETS["astra"],
            "outcome": outcome,
            "elapsed_s": seconds,
            "startedAt": t.isoformat(),
            "completedAt": (t + timedelta(seconds=seconds)).isoformat(),
        },
    )


@pytest.mark.parametrize("level", [None, 4])
def test_match_requires_si_plan_and_replay_packets(tmp_path, monkeypatch, level):
    source = tmp_path / "source"
    paired = tmp_path / "paired"
    files = ("run.py", "packages.txt", "coating.md" if level else "task.md")
    version = {
        "base": {},
        "overlay": {},
        "files": {f: digest(pilot.HERE / f) for f in files},
    }
    monkeypatch.setattr(pilot, "version", lambda: version)
    monkeypatch.setattr(pilot, "qualify", lambda: None)
    monkeypatch.setattr(pilot, "launch", lambda *_: pytest.fail("Unexpected replay"))
    pilot.prepare(source, 123, level)
    plan = read_json(source / "plan.json")
    for arm in pilot.ARMS:
        timeout = arm == "open"
        skipped = arm == "general"
        record(
            source,
            arm,
            seconds=601 if timeout else 90,
            outcome="completed" if timeout or skipped else "failed",
        )
        folder = source / arm
        (folder / "solution.py").write_text("# do not run")
        (folder / "report.md").write_text("Public fixture")
        write_json(folder / "results.json", pilot.sample(plan["seeds"][0], level)[1])
        pilot.grade(source, arm, execute=not skipped)
        grade = read_json(source / "grades" / arm / "grade.json")
        assert grade["status"] == (
            "timeout" if timeout else "scored" if skipped else "failed"
        )
        assert not any(grade["repro"].values())
        for i, seed in enumerate(plan["seeds"]):
            dest = source / "grades" / arm / str(i)
            assert read_json(dest / "case.json") == pilot.sample(seed, level)[0]
            assert not (dest / "solution.py").exists()
    pilot.match(paired, source)
    other = read_json(paired / "plan.json")
    assert other["schema"] == plan["schema"] == pilot.SCHEMA
    assert other["model"] == "nemotron" and other["seeds"] == plan["seeds"]
    assert other["paired_plan"] == digest(source / "plan.json")
    replay = source / "grades" / "open" / "1" / "case.json"
    replay.write_text(replay.read_text().replace('"dry_m"', '"dry_nm"'))
    with pytest.raises(ValueError, match="Unmatched replay"):
        pilot.match(tmp_path / "mixed", source)


def test_historical_plan_rejected_before_use(tmp_path):
    write_json(tmp_path / "plan.json", {"seeds": [1, 2], "level": None})
    with pytest.raises(ValueError, match="SI comparison"):
        pilot.match(tmp_path / "paired", tmp_path)
    with pytest.raises(ValueError, match="SI comparison"):
        pilot.grade(tmp_path, "open")
    with pytest.raises(ValueError, match="SI comparison"):
        pilot.blind(tmp_path)
    with pytest.raises(ValueError, match="SI comparison"):
        pilot.summarize(tmp_path)
    assert not (tmp_path / "blind").exists()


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
    assert result["schema"] == pilot.SCHEMA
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
        study[label + "_supersaturation"] = [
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
