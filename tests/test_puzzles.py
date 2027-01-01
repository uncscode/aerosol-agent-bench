"""Synthetic public fixtures. No private prompts, answers or model calls."""

from copy import deepcopy

import pytest

from aeroagentbench.evaluation import read_json, write_json
from puzzles import rubric, session


def example(x):
    row = {
        "title": "Scale",
        "question": "Return x, 2x and 3x.",
        "inputs": {"x": x},
        "groups": {"anchor": ["a"], "inference": ["b"], "forecast": ["c"]},
    }
    return [row, {"a": x, "b": 2 * x, "c": 3 * x}]


def bank():
    return {key: [example(i), example(i + 1)] for i, key in enumerate(rubric.KEYS, 1)}


def test_private_contract():
    inputs = bank()
    rubric.validate(inputs)
    for bad in [False, float("nan"), float("inf"), "1", 10**400]:
        broken = deepcopy(inputs)
        broken["01"][0][1]["a"] = bad
        with pytest.raises(ValueError):
            rubric.validate(broken)
    inputs["01"][1] = inputs["01"][0]
    with pytest.raises(ValueError):
        rubric.validate(inputs)
    with pytest.raises(ValueError):
        rubric.validate({})


@pytest.mark.parametrize("broken", ["a", "b", "c"])
def test_wrong_numbers_block_reasoning_credit(broken):
    variants = bank()["01"]
    a = {**variants[0][1], broken: -1}
    b = variants[1][1]
    g = rubric.measure(variants, a, a, b)
    vote = dict.fromkeys(rubric.CRITERIA, 1)
    scored = rubric.total(g, [vote, vote])
    criterion = {"a": "balance", "b": "rival", "c": "sensitivity"}[broken]
    assert scored["evidence"][criterion] == 0
    group = rubric.GATES[criterion]
    assert scored["score"] == 9.5 - rubric.WEIGHTS[group] / 2
    assert scored["stages"][group] == [0, 1]


def test_fresh_inputs_and_replay_agreement_required():
    variants = bank()["01"]
    a = variants[0][1]
    b = variants[1][1]
    vote = dict.fromkeys(rubric.CRITERIA, 1)
    for original in [{}, None, {"a": True, "b": 1e90, "c": "3"}]:
        g = rubric.measure(variants, a, original, b)
        assert rubric.total(g, [vote, vote])["score"] == 0
    g = rubric.measure(variants, a, a, None)
    assert not g["reproduced"] and g["science"] == 3.75
    with pytest.raises(ValueError):
        rubric.total(g, [vote])
    for invalid in [[0, ""], [True, "yes"], [0.5, "half"], [1]]:
        with pytest.raises(ValueError):
            rubric.rating(dict.fromkeys(rubric.CRITERIA, invalid))


def record(root, name, provider, model, elapsed=90, *, execution=None):
    write_json(
        root / f"{name}.json",
        {
            "thread": name,
            "provider": provider,
            "model": model,
            "executedModel": execution or model,
            "outcome": "completed",
            "startedAt": "2027-01-01T00:00:00Z",
            "completedAt": "2027-01-01T00:01:30Z"
            if elapsed == 90
            else "2027-01-01T00:10:01Z",
            "elapsed_s": elapsed,
        },
    )


@pytest.mark.parametrize("seconds", [90, 601])
def test_public_pilot(tmp_path, monkeypatch, seconds):
    root = tmp_path / "pilot"
    source = tmp_path / "fixture.json"
    write_json(source, bank())
    monkeypatch.setattr(session, "qualify", lambda: None)
    monkeypatch.setattr(session, "fingerprints", dict)
    session.prepare(root, source)
    folder = root / "attempt"
    assert sorted(p.name for p in folder.iterdir()) == ["TASK.md", "case.json"]
    assert "reference" not in (folder / "case.json").read_text()
    record(root, "astra", "codex-t3", "gpt-6.3-astra", seconds)
    (folder / "solution.py").write_text(
        "def solve(key,inputs):\n x=inputs['x']\n return {'a':x,'b':2*x,'c':3*x}\n"
    )
    write_json(folder / "results.json", {k: v[0][1] for k, v in bank().items()})
    write_json(folder / "report.json", {k: "Astra evidence" for k in rubric.KEYS})
    session.grade(root, execute=True)
    papers = read_json(root / "review/papers.json")
    if seconds > 600:
        assert session.summary(root)["score"] == 0 and papers == {}
        assert not (root / "grading/0").exists()
        return
    assert len(papers) == 10 and "Astra" not in str(papers)
    for name, (provider, model, execution) in session.JUDGES.items():
        record(root, name, provider, model, execution=execution)
        write_json(
            root / name / "ratings.json",
            {
                k: {key: [int(name == "opus"), "fixture"] for key in rubric.CRITERIA}
                for k in papers
            },
        )
    assert session.summary(root)["score"] == 9
    carbon = root / "carbon.json"
    original = carbon.read_text()
    carbon.write_text(original.replace("gemini-4-carbon-high", "gemini-4-carbon-low"))
    with pytest.raises(ValueError, match="confirmed reviewers"):
        session.summary(root)
    carbon.write_text(original)
    (root / "carbon/ratings.json").write_text("{}")
    with pytest.raises(ValueError, match="coverage"):
        session.summary(root)
    (folder / "solution.py").write_text("pass")
    with pytest.raises(ValueError, match="evidence"):
        session.summary(root)
    (root / "bank.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        session.load(root)
