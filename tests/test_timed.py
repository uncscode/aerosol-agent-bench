"""Public, generated test inputs. No agent records or private data."""

from datetime import UTC, datetime, timedelta

import pytest
from particula.dynamics.dilution import get_dilution_step
from particula.dynamics.properties.wall_loss_coefficient import (
    get_spherical_wall_loss_coefficient,
)

from aeroagentbench.evaluation import read_json, write_json
from native.physics import EDDY, FLOWS, packet, predict, wall_rate
from native.score import combine, component, efficiency, first_native
from native.session import IDS, blind, grade, prepare, summarize, timing


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0, 1),
        (179.999, 1),
        (180, 0.75),
        (299.999, 0.75),
        (300, 0.5),
        (479.99, 0.5),
        (480, 0.25),
        (600, 0.25),
        (600.001, 0),
    ],
)
def test_cutoff(seconds, expected):
    assert efficiency(seconds) == expected
    info = record("test", seconds)
    assert timing(info)[2] == ("timeout" if seconds > 600 else "scored")


def test_preinstalled_environment_is_outside_both_timers(tmp_path):
    info = record("prepared", 179)
    session = datetime.fromisoformat(info["startedAt"]).timestamp()
    # A qualification probe ran during the preceding ten-minute setup.
    (tmp_path / "first.jsonl").write_text(f"{session - 590}\n{session + 7}\n")
    start, elapsed, status = timing(info)
    assert status == "scored" and elapsed == 179
    assert efficiency(elapsed) == 1
    assert first_native(tmp_path, start, elapsed) == 7


def test_first_native(tmp_path):
    assert first_native(tmp_path, 1000, 15) is None
    (tmp_path / "first.jsonl").write_text("0\nmalformed\n1001.2\n1001\n2000\n")
    assert first_native(tmp_path, 1000, 15) == 1
    assert first_native(tmp_path, 1000, 0.5) is None


def test_seeded_chamber_in_si():
    data, truth = packet(1, 7)
    assert data["flow_options_m3_s"] == [1e-5, 3e-5, 7e-5, 1.4e-4, 2.5e-4]
    study, target = data["studies"]["01"], truth["01"]
    assert study["initial_m3"] == [958_000_000, 361_000_000]
    assert study["measured_m3"] == pytest.approx([4.6548914521e8, 3.2766415434e8])
    assert target["flow_m3_s"] == 1e-5
    assert target["exchange_s"] == pytest.approx(7.0069718956e-5)
    assert target["sample"] == pytest.approx([4.8060366833e8, 3.0919174099e8])
    assert target["forecast"] == pytest.approx([5.5667855938e7, 1.9053730510e8])
    assert target["switch"] == pytest.approx([4.7548299216e7, 1.6274607028e8])


def test_reference_and_trace():
    data, truth = packet(1, 7)
    assert truth == packet(1, 1)[1]
    for key, s in data["studies"].items():
        target = truth[key]
        for d, v in s["transport"]:
            for eddy in EDDY:
                args = [eddy, d, v, s["radius_m"]]
                assert wall_rate(*args) == pytest.approx(
                    get_spherical_wall_loss_coefficient(*args), rel=1e-10, abs=1e-16
                )
        records = []
        for i, (d, v) in enumerate(s["transport"]):
            args = [target["eddy_s"], d, v, s["radius_m"]]
            records.append(
                {
                    "kind": "wall",
                    "args": args,
                    "value": float(get_spherical_wall_loss_coefficient(*args)),
                }
            )
            for factor, n, dt in [
                (1, s["initial_m3"][i], s["sample_s"]),
                (1, target["sample"][i], s["future_s"]),
                (s["flow_factor"], target["sample"][i], s["future_s"]),
            ]:
                args = [target["exchange_s"] * factor, n, dt]
                records.append(
                    {
                        "kind": "dilution",
                        "args": args,
                        "value": float(get_dilution_step(*args)),
                    }
                )
        row = component(s, target, target, records, [])
        assert row == {"science": 4, "identity": 1, "valid": True, "native": 2}
        assert combine(row, row, 1, 1, True, 121, "scored")["score"] == 10
        assert combine(row, row, 1, 1, True, 601, "timeout")["score"] == 0
        assert combine(row, row, 1, 1, False, 121, "scored")["score"] == 6
        wrong = component(s, target, {**target, "forecast": [1, 2]}, records, [])
        assert combine(row, wrong, 1, 1, True, 121, "scored")["efficiency"] == 0
        assert component(s, target, target, records, ["dilution"])["native"] == 1
        assert component(s, target, target, records[:-1], [])["native"] == 1
        assert component(s, target, target, [], [])["native"] == 0
        # Same survival fraction, but the native call used the wrong density scale.
        records[1]["args"][1] /= 1e6
        records[1]["value"] /= 1e6
        assert component(s, target, target, records, [])["native"] == 1


def record(name, seconds):
    start = datetime(2025, 1, 1, tzinfo=UTC)
    return {
        "thread": name,
        "provider": "codex-t3",
        "model": "gpt-6.3-astra",
        "executedModel": "gpt-6.3-astra",
        "elapsed_s": seconds,
        "outcome": "completed",
        "startedAt": start.isoformat(),
        "completedAt": (start + timedelta(seconds=seconds)).isoformat(),
    }


def test_timed_integration(tmp_path):
    root = tmp_path / "fixture"
    prepare(root, "calibration", 7, 27)
    for name in ("astra-1", "astra-2", "panel-a", "panel-b"):
        write_json(
            root / f"{name}.json", record(name, 650 if name == "astra-2" else 200)
        )
    folder = root / "astra-1"
    (folder / "report.md").write_text("example")
    (folder / "solution.py").write_text("""import json, math
from particula.dynamics.dilution import get_dilution_step
from particula.dynamics import get_spherical_wall_loss_coefficient
rows={}
data=json.load(open("case.json"))
flow=data["flow_options_m3_s"][0]
for k,s in data["studies"].items():
    r=s["radius_m"]
    rate=flow/(4*math.pi*r**3/3)
    walls=[float(get_spherical_wall_loss_coefficient(.02,d,v,r)) for d,v in s["transport"]]
    def step(ns,t,f):
        return [float(get_dilution_step(rate*f,n,t))*math.exp(-w*t) for n,w in zip(ns,walls)]
    sample=step(s["initial_m3"],s["sample_s"],1)
    rows[k]=dict(flow_m3_s=flow,eddy_s=.02,wall_s=walls,sample=sample,forecast=step(sample,s["future_s"],1),switch=step(sample,s["future_s"],s["flow_factor"]))
json.dump(rows,open("results.json","w"))
""")
    items = read_json(folder / "case.json")["studies"]
    results = {}
    for k, s in items.items():
        row = predict(s, FLOWS[0], EDDY[0])
        del row["exchange_s"]
        results[k] = {**row, "flow_m3_s": FLOWS[0], "eddy_s": EDDY[0]}
    write_json(folder / "results.json", results)
    g = grade(root, "astra-1", True)
    assert all(g["repro"].values())
    assert all(x["native"] == 2 for p in g["parts"] for x in p.values())
    assert grade(root, "astra-2", True)["status"] == "timeout"
    assert not (root / "grades" / "astra-2" / "0").exists()
    blind(root)
    keys = read_json(root / "key.json")
    assert len(keys) == 1
    for p, r in (("panel-a", 1), ("panel-b", 0.5)):
        write_json(
            root / p / "ratings.json",
            {k: {i: [r, "exercise"] for i in IDS} for k in keys},
        )
    runs = summarize(root, "Fixture")["runs"]
    assert all(s["native"] == 2 and s["discovery"] >= 0.75 for s in runs[0]["cases"])
    assert all(s["score"] == 0 for s in runs[1]["cases"])


def test_exact_grid_and_relative_reproduction():
    from native.score import agrees, reproduced

    truth = packet(1, 7)[1]["01"]
    assert reproduced(truth, truth)
    assert not reproduced({**truth, "flow_m3_s": FLOWS[1]}, truth)
    assert not reproduced({**truth, "flow_m3_s": 0.6}, truth)
    assert not reproduced({**truth, "eddy_s": truth["eddy_s"] * 1.00000001}, truth)
    assert not agrees(2.51e-13, 5.02e-13)
    assert not agrees(10**400, 1.0)


def test_participant_changes_and_replay_failures_are_local(tmp_path, monkeypatch):
    root = tmp_path / "experiment"
    prepare(root, "calibration", 7, 22)
    for name in ("astra-1", "astra-2"):
        write_json(root / f"{name}.json", record(name, 100))
        folder = root / name
        (folder / "report.md").write_text("report")
        (folder / "solution.py").write_text("pass")
        write_json(folder / "results.json", {})
    (root / "astra-1" / "case.json").write_text("not the assigned data")
    assert grade(root, "astra-1", True)["status"] == "failed"
    fresh = read_json(root / "plan.json")["runs"]["astra-2"]["keys"][1]

    def replay(folder, source, data):
        if folder.name == "0":
            raise ValueError("Replay timeout")
        return packet(fresh, 7)[1], []

    monkeypatch.setattr("native.session.replay", replay)
    g = grade(root, "astra-2", True)
    assert g["errors"] == ["Replay timeout"]
    assert not any(g["repro"].values())
    assert g["parts"][1]["01"]["science"] == 4
