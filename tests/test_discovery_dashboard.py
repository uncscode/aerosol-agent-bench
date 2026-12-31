"""Check the offline discovery report using only synthetic score summaries."""

from html import escape

from reports.discovery import render


def attempt(model="Astra", block=1, status="scored"):
    cases = []
    for n in range(6):
        a, b = (1, 0.5) if n % 2 else (0.5, 1)
        cases.append(
            {
                "id": f"{n + 1:02}",
                "discovery": 2.3,
                "forecast": 1.8,
                "intervention": 1.5,
                "review_a": a,
                "review_b": b,
                "score": 6.35,
            }
        )
    return {
        "id": f"r{block:02}",
        "model": model,
        "block": block,
        "elapsed_s": 123.4,
        "status": status,
        "cases": cases,
    }


def batch(*runs, phase="evaluation", label="Round one"):
    return {"label": label, "level": 3, "phase": phase, "runs": list(runs)}


def test_evaluation_by_model_and_block_keeps_failures_in_denominator():
    failed = attempt(block=2, status="failed")
    failed["elapsed_s"] = None
    failed["cases"] = [{"id": str(i), "score": 0} for i in range(6)]
    html = render({"rounds": [batch(failed, attempt("Birch"), attempt())]})
    first, second = html.split("<article>")[1:]
    assert "Astra" in first and "1 / 2 scored" in first
    assert f"<strong>{6.35 / 2:.2f}</strong>" in first
    assert "Judge gap 0.50" in first
    assert "Forecast <b>0.90</b> / 3" in first
    assert "Intervention <b>0.75</b> / 2" in first
    assert "Review <b>0.38</b> / 2" in first
    assert "Birch" in second and "<strong>6.35</strong>" in second
    assert "Discovery <b>2.30</b> / 3" in second
    assert "Review <b>0.75</b> / 2" in second
    assert html.index("Block 1") < html.index("Block 2")
    assert html.count('class="attempt"') == 3
    assert html.count('scope="row"') == 18
    assert "<td>0.50</td><td>1.00</td><td>0.50</td><td>6.35</td>" in html
    assert "123.4 s" in html and "Time unavailable" in html
    assert html.count("No review") == 6
    assert "Failed" in html


def test_evaluation_weights_attempts_equally_across_unequal_rounds():
    mixed = attempt()
    for case in mixed["cases"][:3]:
        case.update(discovery=0.3, score=4.35)
    html = render(
        {
            "rounds": [
                batch(mixed),
                batch(attempt(), attempt(block=2), label="Round two"),
            ]
        }
    )
    assert "3 / 3 scored" in html
    assert "<strong>6.02</strong>" in html
    assert "Discovery <b>1.97</b> / 3" in html
    assert "<b>5.35 / 10</b>" in html


def test_calibration_shows_round_means_in_order_separately_from_evaluation():
    low, target = attempt(), attempt()
    for case in low["cases"]:
        case.update(discovery=0.3, score=4.35)
    for case in target["cases"]:
        case.update(discovery=1.45, score=5.5)
    rounds = [
        batch(low, phase="calibration", label="Pilot 1"),
        batch(target, phase="calibration", label="Pilot 2"),
        batch(attempt(), phase="calibration", label="Pilot 3"),
        batch(attempt("Birch")),
    ]
    evaluation, calibration = render({"rounds": rounds}).split(
        '<section id="calibration">'
    )
    assert "Astra" not in evaluation and "Pilot" not in evaluation
    assert "Birch" in evaluation and "Birch" not in calibration
    assert "4.5–5.5" in calibration and "Pilot 1 · Level 3" in calibration
    assert (
        calibration.index("Below")
        < calibration.index("In range")
        < calibration.index("Above")
    )
    assert "<b>5.50</b> In range" in calibration
    assert "left:55.0000%" in calibration


def test_empty_and_failed_only_groups():
    empty = render({"rounds": []})
    assert "No evaluation attempts" in empty and "No calibration rounds" in empty
    html = render(
        {"rounds": [batch(attempt(status="failed")), batch(phase="calibration")]}
    )
    assert "No attempts recorded" in html
    assert "0 / 1 scored" in html and "Judge gap —" in html
    assert "<strong>0.00</strong>" in html


def test_private_fields_are_omitted_and_display_text_is_escaped():
    label = '<script>"& $evaluation</script>'
    run = attempt(label)
    run.update(id=label, trace="PRIVATE_TRACE")
    run["cases"][0].update(id=label, answer="PRIVATE_ANSWER")
    item = batch(run, label=label)
    item["notes"] = "PRIVATE_NOTES"
    html = render({"rounds": [item], "transcript": "PRIVATE_TRANSCRIPT"})
    assert "PRIVATE_" not in html
    assert html.count(escape(label)) == 5
    assert "<script" not in html and " src=" not in html and "url(" not in html
    assert "href=" not in html.replace('href="#', "")


def test_failed_calibration_cannot_hit_target():
    run = attempt()
    for row in run["cases"]:
        row.update(
            discovery=3, forecast=3, intervention=2, review_a=2, review_b=2, score=10
        )
    html = render(
        {"rounds": [batch(run, attempt(status="failed", block=2), phase="calibration")]}
    )
    assert "<b>5.00</b> Incomplete" in html
    assert "In range" not in html
