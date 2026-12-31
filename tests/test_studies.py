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
        f * r
        for f, r in zip(flags, [1 / 3000, 5e-4, 1e-12 / 3, 5e5, 1e-11 / 3], strict=True)
    ]

    def rhs(t, x):
        n, m, tracer = x
        return [
            j - (2 * d + w) * n - k * n * n,
            2e-19 * j + g - (2 * d + w) * m,
            -2 * d * tracer,
        ]

    state = [2.1e9, 1.2e-8, 2e-8]
    ref = solve_ivp(rhs, [0, 1440], state, rtol=1e-11, atol=[1e-5, 1e-22, 1e-22])
    assert ref.success
    assert advance(state, rates, [2, 1, 1, 1, 1], 1440) == pytest.approx(
        ref.y[:, -1], rel=1e-9, abs=0
    )


def test_public_packet_in_si():
    # Physical values from the original public fixture, converted to SI.
    data, truth = packet(3, 1)
    item = data["studies"]["02"]
    assert item["initial"] == [2.827e9, 1.1e-8, 2.6e-8]
    assert item["measurements"][0] == {
        "time_s": 180,
        "N": 2424594748.0,
        "M": 9.9915903e-9,
        "T": 2.60070585e-8,
    }
    assert truth["02"]["forecast"] == pytest.approx(
        [6.3267088493234e8, 2.9183150659911243e-9], rel=1e-12, abs=0
    )
    assert truth["02"]["intervention"] == pytest.approx(
        [2.7638602562455317e9, 8.935649846567749e-9], rel=1e-12, abs=0
    )


def test_instrument():
    _, ref = packet(3, 1)
    for level, (count, sigma, names) in LEVELS.items():
        data, truth = packet(3, level)
        assert ref == truth
        assert len(data["studies"]) == 6
        for item in data["studies"].values():
            readings = item["measurements"]
            assert [row["time_s"] for row in readings] == list(
                range(2160 // count, 2161, 2160 // count)
            )
            for row in readings:
                assert row.keys() == {"time_s", *names}
                assert all(row[channel] > 0 for channel in names)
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
    assert agrees([1e9, 1e-10], [1e9, 1.00000001e-10])
    assert not agrees([1e9, 1e-10], [1e9, 1.1e-10])
    assert not agrees([1e9, 1e-10], [1e9, 0])
    assert prediction([1e9, 1e-10], [1e9, 2e-10], 2) == pytest.approx(1 + 2**-10)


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
    json.dump({k:{'forecast':[1e9,1e-8]} for k in json.load(src)['studies']},out)
""")
        write_json(
            folder / "results.json",
            {f"{i:02}": {"forecast": [1e9, 1e-8]} for i in range(1, 7)},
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
    prompt = (root / "astra-1" / "TASK.md").read_text()
    for term in ("time_s", "kg m⁻³", "m³ s⁻¹", "m⁻³ s⁻¹", "2e-19 kg", "3600 s"):
        assert term in prompt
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
