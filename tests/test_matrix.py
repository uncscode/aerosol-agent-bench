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


def record(root, name, model):
    write_json(
        root / f"{name}.json",
        {
            "thread": name,
            "provider": {
                "astra": "codex-t3",
                "opus": "claudeAgent",
                "nemotron": "opencode",
            }[model],
            "model": catalog.MATRIX_TARGETS[model],
            "executedModel": None,
            "elapsed_s": 90,
            "startedAt": "2026-01-01T00:00:00Z",
            "completedAt": "2026-01-01T00:01:30Z",
            "outcome": "completed",
        },
    )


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


def test_fresh_credit_and_blind_answers_require_submitted_numbers(
    tmp_path, monkeypatch
):
    root = tmp_path / "matrix"
    monkeypatch.setattr(session, "qualify", lambda: None)
    monkeypatch.setattr(session, "fingerprints", dict)
    session.prepare(root, 123)
    runs = session.plan(root)
    name = "astra-general-1"
    folder = root / name
    truth = catalog.packet(runs[name], 0)[1]
    partial, wrong, *rest = truth
    first, second, *_ = truth[partial]
    wrong_field = next(iter(truth[wrong]))
    submitted = {
        partial: {
            first: truth[partial][first],
            second: "identity",
            "author": "identity",
            "extra": 1,
        },
        wrong: {wrong_field: -1e90},
    }
    for key, invalid in zip(rest, [True, "identity", 10**400, None, [], {}]):
        submitted[key] = {next(iter(truth[key])): invalid}
    submitted[rest[-2]] = {"author": "identity"}
    # The final problem has no submitted row at all.
    write_json(folder / "results.json", submitted)
    write_json(folder / "report.json", {k: "Astra example" for k in truth})
    (folder / "solution.py").write_text("pass")

    def replay(path, folder, data):
        return catalog.packet(runs[name], int(path.name))[1], {"imports": []}

    monkeypatch.setattr(session, "replay", replay)
    for attempt, run in runs.items():
        if run["block"] != "1":
            continue
        record(root, attempt, run["model"])
        session.grade(root, attempt)
        audit = (
            {k: ["hand", "fixture"] for k in (partial, wrong)}
            if attempt == name
            else {}
        )
        write_json(session.grade_path(root, attempt).with_name("methods.json"), audit)

    cases = read_json(session.grade_path(root, name))["cases"]
    assert cases[partial]["science"] == pytest.approx(4 / len(truth[partial]))
    assert cases[wrong]["science"] == pytest.approx(2 / len(truth[wrong]))
    assert all(cases[k]["science"] == 0 and not cases[k]["review"] for k in rest)
    assert all(
        not case["reproducibility"] and not case["efficiency"]
        for case in cases.values()
    )
    session.blind(root, "1")
    papers = read_json(root / "review-1" / "papers.json")
    ids = read_json(root / "key-1.json")["ids"]
    assert {ids[p][1]: paper["answer"] for p, paper in papers.items()} == {
        partial: {first: truth[partial][first]},
        wrong: {wrong_field: -1e90},
    }
    assert all(paper["report"] == "[masked] example" for paper in papers.values())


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


@pytest.mark.parametrize("model", [None, "astra", "opus"])
def test_all_scores_and_review_bindings(tmp_path, monkeypatch, model):
    from reports.matrix import render

    root = tmp_path / "matrix"
    monkeypatch.setattr(session, "qualify", lambda: None)
    monkeypatch.setattr(session, "fingerprints", dict)
    single = model is not None
    flags = {"astra_only": model == "astra", "opus_only": model == "opus"}
    session.prepare(root, 456, **flags, multistep=single)
    runs = session.plan(root)

    def replay(path, folder, data):
        run = runs[folder.name]
        return catalog.packet(run, int(path.name))[1], {"imports": [], "calls": {}}

    monkeypatch.setattr(session, "replay", replay)
    for name, run in runs.items():
        folder = root / name
        record(root, name, run["model"])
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
        assert len(papers) == (60 if single else 120)
        for j in "ab":
            panel = f"panel-{block}-{j}"
            record(root, panel, "astra")
            write_json(
                root / panel / "ratings.json", {p: [1, "complete"] for p in papers}
            )
    records = session.summary(root)
    assert len(records) == (300 if single else 600) and all(
        r["score"] == 10 for r in records
    )
    html = render(records, **flags)
    assert "secret report" not in html and "Handwritten physics" in html
    with pytest.raises(ValueError):
        render(records[:-1], **flags)
    if single:
        payload = json.loads(html.split('id="data">')[1].split("</script>")[0])
        assert list(payload["models"]) == [model]
        assert all(r["stages"] == {"baseline": 1, "followup": 1} for r in records)
        return
    outage = {
        ("nemotron", "open", "1"): "quota exhausted",
        ("nemotron", "general", "4"): "not launched",
    }
    partial = [r for r in records if (r["model"], r["arm"], r["block"]) not in outage]
    with pytest.raises(ValueError):
        render(partial)
    with pytest.raises(ValueError):
        render(records, unavailable=outage)
    provisional = render(partial, unavailable=outage)
    payload = json.loads(provisional.split('id="data">')[1].split("</script>")[0])
    assert payload["unknown"] == 58
    assert len(payload["rows"]) == 600
    assert sum(r["score"] is None for r in payload["rows"]) == 20
    assert all(r["method"] is None for r in payload["rows"] if r["score"] is None)
    first = root / "panel-1-a" / "ratings.json"
    second = root / "panel-2-a" / "ratings.json"
    a, b = first.read_bytes(), second.read_bytes()
    first.write_bytes(b)
    second.write_bytes(a)
    with pytest.raises(ValueError, match="Incomplete panel"):
        session.summary(root)
    first.write_bytes(a)
    second.write_bytes(b)
    (root / "grades" / "astra-open-1" / "methods.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed grades"):
        session.summary(root)


def test_opus_uses_matched_noisy_inputs_and_claude_route():
    args = {"multistep": True, "sigma": 0.25}
    astra = catalog.matrix(184, astra_only=True, **args)
    opus = catalog.matrix(184, opus_only=True, **args)
    assert len(opus) == 30
    for key, run in opus.items():
        other = astra[key.replace("opus-", "astra-")]
        assert run == {**other, "model": "opus"}
    for extra in ({"astra_only": True}, {"calibration": True}):
        with pytest.raises(ValueError):
            catalog.matrix(184, opus_only=True, **args, **extra)
    target = catalog.MATRIX_TARGETS["opus"]
    info = {
        "model": target,
        "provider": "claudeAgent",
        "executedModel": target,
        "outcome": "completed",
        "elapsed_s": 10,
    }
    session.verify_record(info, target)
    for changes in ({"provider": "codex-t3"}, {"executedModel": TARGETS["astra"]}):
        with pytest.raises(ValueError):
            session.verify_record({**info, **changes}, target)
