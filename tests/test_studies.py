"""Public toy inputs and an independent integration of the chamber equations."""

import math
from itertools import product

import pytest
from scipy.integrate import solve_ivp

from aeroagentbench.evaluation import read_json, write_json
from studies import prepare
from studies.panel import blind, evaluate, summarize
from studies.physics import LEVELS, advance, packet
from studies.score import agrees, discovery, prediction, replay


@pytest.mark.parametrize("flags", list(product((0, 1), repeat=5)))
def test_exact_vs_numerical(flags):
    d, w, k, j, g = rates = [
        f * r for f, r in zip(flags, [0.02, 0.03, 2e-5, 30, 0.2], strict=True)
    ]

    def rhs(t, x):
        n, m, tracer = x
        return [
            j - (2 * d + w) * n - k * n * n,
            0.0002 * j + g - (2 * d + w) * m,
            -2 * d * tracer,
        ]

    state = [2100, 12, 20]
    ref = solve_ivp(rhs, [0, 24], state, rtol=1e-11, atol=1e-12)
    assert ref.success
    assert advance(state, rates, [2, 1, 1, 1, 1], 24) == pytest.approx(
        ref.y[:, -1], rel=1e-9
    )


def test_instrument():
    _, ref = packet(3, 1)
    for level, (count, sigma, names) in LEVELS.items():
        data, truth = packet(3, level)
        assert ref == truth
        assert len(data["studies"]) == 6
        for item in data["studies"].values():
            assert len(item["measurements"]) == count
            assert item["measurements"][-1].keys() == {"minute", *names}
            assert item["measurements"][-1]["minute"] == 36
        assert data["log_sigma"] == sigma


def test_components():
    assert discovery(["exchange", "uptake"], ["exchange", "deposition"]) == 1
    for wrong in [None, [], ["exchange"] * 2, ["exchange", {}], ["exchange", "x"]]:
        assert discovery(wrong, ["exchange"]) == 0
    assert prediction([1, 2], [1, 2], 3) == 3
    assert prediction([1, math.exp(0.1)], [1, 1], 2) == pytest.approx(1 + 1 / math.e)
    for invalid in [None, False, True, 0, float("inf"), -1, "1"]:
        assert prediction([invalid, invalid], [1, 1], 3) == 0
    assert agrees({"N": [1]}, {"N": [1 + 1e-8]})
    assert not agrees({"N": [1]}, {"N": [True]})


def test_timeout(tmp_path):
    with pytest.raises(ValueError, match="timeout"):
        replay(b"import time; time.sleep(2)", {}, tmp_path / "test", timeout=0.05)


def test_panel(tmp_path):
    root = tmp_path / "test"
    prepare(root, "calibration", 3, 17)
    for name in ["astra-1", "astra-2", "panel-a", "panel-b"]:
        write_json(
            root / f"{name}.json",
            {
                "thread": name,
                "elapsed_s": 5,
                "model": "gpt-6.3-astra",
                "provider": "codex-t3",
                "outcome": "completed",
                "executedModel": "gpt-6.3-astra",
            },
        )
    for name in ["astra-1", "astra-2"]:
        folder = root / name
        (folder / "solution.py").write_text("""import json
with open('case.json') as src,open('results.json','w') as out:
    json.dump({k:{'forecast':[1000,10]} for k in json.load(src)['studies']},out)
""")
        write_json(
            folder / "results.json",
            {f"{i:02}": {"forecast": [1000, 10]} for i in range(1, 7)},
        )
        (folder / "report.md").write_text("Astra at " + str(folder))
        evaluate(root, name, True)
    blind(root)
    keys = read_json(root / "key.json")
    assert "astra" not in (root / "blind" / "paper01" / "report.md").read_text().lower()
    for panel, points in [("a", 1), ("b", 2)]:
        write_json(
            root / f"panel-{panel}" / "ratings.json",
            {k: {f"{i:02}": [points, "Example"] for i in range(1, 7)} for k in keys},
        )
    summary = summarize(root, "Test")
    for run in summary["runs"]:
        assert run["status"] == "scored"
        assert len(run["cases"]) == 6
        for row in run["cases"]:
            assert row["score"] == pytest.approx(row["forecast"] + 1.5)
    (root / "astra-1" / "report.md").write_text("changed")
    with pytest.raises(ValueError, match="Changed submission"):
        summarize(root, "Test")


def test_matched_inputs_and_locks(tmp_path):
    from studies.panel import plan

    root = tmp_path / "study"
    prepare(root, "evaluation", 5, 11)
    data = plan(root)
    assert len(data["runs"]) == 8
    assert len({seed for x in data["runs"].values() for seed in x["keys"]}) == 8
    for block in range(1, 5):
        a, b = [data["runs"][f"{m}-{block}"] for m in ["astra", "nemotron"]]
        assert a["case"] == b["case"]
        assert a["keys"] == b["keys"]
        assert a["target"] != b["target"]
        assert b["target"].endswith("-free")
    (root / "astra-1" / "TASK.md").write_text("changed")
    with pytest.raises(ValueError, match="changed input"):
        evaluate(root, "astra-1", False)


def test_reject_wrong_model():
    from studies.panel import verify_record

    info = {
        "provider": "opencode",
        "model": "opencode/nemotron-3.5-lightning-free",
        "executedModel": "other",
        "outcome": "completed",
        "elapsed_s": 100,
    }
    with pytest.raises(ValueError, match="Unexpected provider"):
        verify_record(info, info["model"])


def test_reject_incomplete_or_invalid_reviews(tmp_path):
    from studies.panel import rating

    path = tmp_path / "votes"
    write_json(path, {"paper01": {f"{i:02}": [2.1, "reason"] for i in range(1, 7)}})
    with pytest.raises(ValueError, match="Wrong anonymous"):
        rating(path, {"paper02": {}})
    with pytest.raises(ValueError, match="Invalid rating"):
        rating(path, {"paper01": {}})


def test_inconsistent_replay_stops_further_execution(tmp_path):
    root = tmp_path / "bad"
    prepare(root, "calibration", 5, 20)
    folder = root / "astra-1"
    (folder / "solution.py").write_text("open('results.json','w').write('{}')")
    write_json(folder / "results.json", {"01": {}})
    evaluate(root, "astra-1", True)
    report = read_json(root / "grades" / "astra-1" / "grade.json")
    assert "non-reproducible submission" in report["errors"]
    assert not (root / "grades" / "astra-1" / "1").exists()
    assert all(sum(row.values()) == 0 for row in report["cases"].values())


def test_unordered_processes_only():
    assert agrees(
        {"active": ["exchange", "uptake"]}, {"active": ["uptake", "exchange"]}
    )
    assert not agrees({"active": ["exchange"]}, {"active": ["exchange", "exchange"]})
    assert not agrees({"forecast": [1, 2]}, {"forecast": [2, 1]})


@pytest.mark.parametrize("field", ["level", "keys"])
def test_plan_checks_matched_studies(tmp_path, field):
    import json

    from studies.panel import plan

    root = tmp_path / "paired"
    prepare(root, "evaluation", 5, 12)
    config = plan(root)
    if field == "level":
        config["level"] = 6
    else:
        config["runs"]["nemotron-1"]["keys"][1] += 1
    (root / "plan.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Mismatched"):
        plan(root)
