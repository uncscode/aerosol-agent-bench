"""Use synthetic public summaries only for the timed native dashboard."""

import json
import sys
from html import escape

import pytest

from reports.native import main, render


def attempt(model="Aster", block=1, status="scored", elapsed=192.3, first=31.2):
    return {
        "id": f"run-{block}",
        "model": model,
        "provider": "Laboratory",
        "executed_model": "engine-01",
        "block": block,
        "elapsed_s": elapsed,
        "first_native_s": first,
        "status": status,
        "cases": [
            {
                "id": f"case-{n}",
                "science": 3,
                "discovery": 1.5,
                "native": 1,
                "reproducibility": 0.75,
                "efficiency": 0.5,
                "review_a": 1 if n % 2 else 0.5,
                "review_b": 0.5 if n % 2 else 1,
                "score": 6.75,
            }
            for n in range(6)
        ],
    }


def batch(*runs, phase="evaluation", label="Round one", level=3):
    return {"label": label, "level": level, "phase": phase, "runs": list(runs)}


def test_models_cases_and_judge_gap_do_not_add_reviews_twice():
    failed = attempt(block=2, status="failed", elapsed=None, first=None)
    failed["cases"] = [{"id": str(i), "score": 0} for i in range(6)]
    failed["executed_model"] = None
    html = render({"rounds": [batch(failed, attempt("Birch"), attempt())]})
    first, second = html.split("<article>")[1:]
    assert "Aster" in first and "1 / 2 scored · 1 failed · 0 timeouts" in first
    assert "<strong>3.38</strong>" in first and "Mean judge gap <b>0.50</b>" in first
    assert "Science <b>1.50</b> / 4" in first
    assert "Discovery <b>0.75</b> / 2" in first
    assert "Native <b>0.50</b> / 2" in first
    assert "Reproducibility <b>0.38</b> / 1" in first
    assert "Efficiency <b>0.25</b> / 1" in first
    assert "Execution model unconfirmed for 1 of 2" in first
    assert "Birch" in second and "<strong>6.75</strong>" in second
    assert "Discovery <b>1.50</b> / 2" in second
    assert "Mean elapsed <b>192.3 s</b> <small>1 missing" in first
    assert "Mean first native <b>31.2 s</b> <small>1 missing" in first
    assert "First native <b>Unavailable</b>" in html
    assert "Completion <b>Unavailable</b>" in html
    assert html.index("Block 1") < html.index("Block 2")
    assert html.count('<details class="attempt">') == 3
    assert html.count('scope="row"') == 18
    assert "<td>0.50</td><td>1.00</td><td>0.50</td><td>6.75</td>" in html
    assert html.count("No score or review") == 6
    assert ">Failed</span>" in html
    assert "Laboratory" in html and "engine-01" in html


def test_unequal_rounds_are_weighted_by_attempt():
    mixed = attempt()
    for case in mixed["cases"][:3]:
        case.update(science=1, score=4.75)
    html = render(
        {
            "rounds": [
                batch(mixed),
                batch(attempt(), attempt(block=2), label="Round two"),
            ]
        }
    )
    assert "3 / 3 scored" in html and "<strong>6.42</strong>" in html
    assert "Science <b>2.67</b> / 4" in html
    assert "5.75 / 10" in html


def test_deadline_and_explicit_timeouts_count_once_and_keep_recorded_times():
    on_time = attempt(elapsed=600, first=0)
    late = attempt(block=2, elapsed=600.1, first=120)
    explicit = attempt(block=3, status="timeout", elapsed=607.4, first=None)
    missing = attempt(block=4, status="timeout", elapsed=None, first=None)
    html = render({"rounds": [batch(on_time, late, explicit, missing)]})
    assert "1 / 4 scored · 0 failed · 3 timeouts" in html
    assert "<strong>1.69</strong>" in html and "Science <b>0.75</b>" in html
    assert "Mean elapsed <b>602.5 s</b> <small>1 missing" in html
    assert "Mean first native <b>60.0 s</b> <small>2 missing" in html
    assert "First native <b>0.0 s</b>" in html
    assert "Completion <b>600.1 s</b>" in html
    assert "left:20.0000%" in html
    assert html.count(">Timeout</span>") == 3 and html.count("0.00 / 10") == 3
    assert "Over 600 s limit (reported as scored)" in html
    assert late["status"] == "scored"


def test_calibration_keeps_order_and_inclusive_target_separate():
    rounds = []
    for index, score in enumerate([4.4, 4.5, 5.5, 5.6]):
        run = attempt()
        for case in run["cases"]:
            case.update(science=score - 3.75, score=score)
        rounds.append(
            batch(run, phase="calibration", label=f"Pilot {index}", level=index)
        )
    rounds.append(batch(attempt("Birch")))
    evaluation, calibration = render({"rounds": rounds}).split(
        '<section id="calibration">'
    )
    assert "Aster" not in evaluation and "Birch" not in calibration
    assert "Pilot 1 · Level 1" in calibration and "4.5–5.5" in calibration
    assert (
        calibration.index("Below")
        < calibration.index("In range")
        < calibration.index("Above")
    )
    assert "<b>4.50</b> In range" in calibration
    assert "<b>5.50</b> In range" in calibration
    assert "left:55.0000%" in calibration


@pytest.mark.parametrize(
    ("status", "elapsed"), [("failed", 50), ("timeout", None), ("scored", 601)]
)
def test_incomplete_calibration_cannot_meet_target(status, elapsed):
    other = attempt(block=3, status=status, elapsed=elapsed)
    item = batch(attempt(), attempt(block=2), other, phase="calibration")
    html = render({"rounds": [item]})
    assert "<b>4.50</b> Incomplete" in html and "In range" not in html


def test_empty_and_failed_only():
    html = render({"rounds": []})
    assert "No evaluation attempts" in html and "No calibration rounds" in html
    failed = attempt(status="failed", elapsed=None, first=None)
    html = render({"rounds": [batch(failed), batch(phase="calibration")]})
    assert "No attempts recorded" in html and "<strong>0.00</strong>" in html
    assert "Mean judge gap <b>—</b>" in html
    assert "Mean first native <b>—</b> <small>1 missing" in html


def test_escaped_text_and_private_fields_stay_offline():
    label = '<script>"& $evaluation</script>'
    run = attempt(label)
    run.update(id=label, provider=label, executed_model=label, trace="PRIVATE_TRACE")
    run["cases"][0].update(id=label, answer="PRIVATE_ANSWER")
    item = batch(run, label=label)
    item["notes"] = "PRIVATE_NOTES"
    html = render({"rounds": [item], "transcript": "PRIVATE_TRANSCRIPT"})
    assert "PRIVATE_" not in html and html.count(escape(label)) == 7
    assert "<script" not in html and " src=" not in html and "url(" not in html
    assert "href=" not in html.replace('href="#', "")


def test_cli_reads_round_files_and_protects_outputs(monkeypatch, tmp_path, capsys):
    pilot, test = tmp_path / "pilot.json", tmp_path / "test.json"
    output = tmp_path / "native.html"
    pilot.write_text(json.dumps(batch(attempt(), phase="calibration", level=1)))
    test.write_text(json.dumps(batch(attempt("Birch"))))
    monkeypatch.setattr(
        sys, "argv", ["reports.native", str(output), str(pilot), str(test)]
    )
    main()
    html = output.read_text()
    assert "Aster" in html and "Birch" in html
    with pytest.raises(SystemExit):
        main()
    assert output.read_text() == html
    monkeypatch.setattr(sys, "argv", ["reports.native", __file__, str(test)])
    with pytest.raises(SystemExit):
        main()
    assert "outside the repository" in capsys.readouterr().err
    pilot.write_text(json.dumps(batch(attempt(), level=1)))
    another = tmp_path / "mixed.html"
    monkeypatch.setattr(
        sys, "argv", ["reports.native", str(another), str(pilot), str(test)]
    )
    with pytest.raises(SystemExit):
        main()
    assert "different evaluation levels" in capsys.readouterr().err
    assert not another.exists()
