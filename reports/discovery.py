"""Render an offline process discovery report from the CLI's score summaries."""

from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import fmean
from string import Template

COMPONENTS = (
    ("discovery", "Discovery", 3),
    ("forecast", "Forecast", 3),
    ("intervention", "Intervention", 2),
    ("review", "Review", 2),
)


def _text(value):
    return escape(str(value))


def _groups(runs, key):
    groups = defaultdict(list)
    for run in runs:
        groups[run[key]].append(run)
    return groups


def _points(run, field="score"):
    if run["status"] != "scored":
        return 0.0
    cases = run["cases"]
    if field == "review":
        return fmean((c["review_a"] + c["review_b"]) / 2 for c in cases)
    return fmean(c[field] for c in cases)


def _mean(runs):
    return fmean(map(_points, runs))


def _completion(runs):
    return f"{sum(r['status'] == 'scored' for r in runs)} / {len(runs)} scored"


def _gap(case):
    return abs(case["review_a"] - case["review_b"])


def _model(model, runs):
    gaps = [_gap(c) for r in runs if r["status"] == "scored" for c in r["cases"]]
    gap = f"{fmean(gaps):.2f}" if gaps else "—"
    telemetry = sum(r.get("executed_model", True) is None for r in runs)
    warning = (
        f"<p>Execution model unconfirmed for {telemetry} of {len(runs)} attempts.</p>"
        if telemetry
        else ""
    )
    segments, legend = [], []
    for key, name, maximum in COMPONENTS:
        points = fmean(_points(r, key) for r in runs)
        segments.append(f'<i class="{key}" style="width:{10 * points:.4f}%"></i>')
        legend.append(
            f'<span><i class="{key}"></i>{name} <b>{points:.2f}</b> / {maximum}</span>'
        )
    return f"""
    <article>
      <div class="headline">
        <h3>{_text(model)}</h3>
        <span class="stats">{_completion(runs)} · Judge gap {gap}</span>
        <span class="score"><strong>{_mean(runs):.2f}</strong> / 10</span>
      </div>
      <div class="stack" aria-hidden="true">{"".join(segments)}</div>
      <div class="legend">{"".join(legend)}</div>
      {warning}
    </article>"""


def _models(runs):
    by_model = _groups(runs, "model")
    return "".join(_model(name, group) for name, group in by_model.items())


def _case_row(case, scored):
    if scored:
        values = "".join(
            f"<td>{case[key]:.2f}</td>"
            for key in ("discovery", "forecast", "intervention", "review_a", "review_b")
        )
        values += f"<td>{_gap(case):.2f}</td><td>{case['score']:.2f}</td>"
    else:
        values = '<td colspan="6">No review</td><td>0.00</td>'
    return f'<tr><th scope="row">{_text(case["id"])}</th>{values}</tr>'


def _attempt(run):
    scored = run["status"] == "scored"
    elapsed = run["elapsed_s"]
    time = "Time unavailable" if elapsed is None else f"{elapsed:.1f} s"
    status = "Scored" if scored else '<b class="failed">Failed</b>'
    rows = "".join(_case_row(c, scored) for c in run["cases"])
    return f"""
    <details class="attempt">
      <summary>
        <span class="name">{_text(run["model"])} <small>{_text(run["id"])}</small></span>
        <span class="stats">{time} · {status}</span>
        <b>{_points(run):.2f} / 10</b>
      </summary>
      <div class="scroll" tabindex="0" role="region" aria-label="Case scores">
        <table>
          <thead><tr><th>Case</th><th>Discovery</th><th>Forecast</th>
            <th>Intervention</th><th>Judge A</th><th>Judge B</th>
            <th>Gap</th><th>Total</th></tr></thead>
          <tbody>{rows}</tbody>
        </table>
      </div>
    </details>"""


def _blocks(runs):
    parts = []
    for block, group in sorted(_groups(runs, "block").items()):
        parts.append(f"<h4>Block {_text(block)}</h4>")
        parts.extend(_attempt(run) for run in group)
    return "".join(parts)


def _round_label(item):
    return f"{_text(item['label'])} · Level {_text(item['level'])}"


def _evaluation(rounds):
    runs = [r for item in rounds for r in item["runs"]]
    if not runs:
        return "<p>No evaluation attempts recorded.</p>"
    details = []
    for item in rounds:
        if item["runs"]:
            details.append(f"<h3>{_round_label(item)}</h3>{_blocks(item['runs'])}")
    return f"""
    <p>Each model’s mean includes all evaluation attempts. Each attempt counts
       equally and scores the average of six cases, or zero on failure.
       Numerical points average the original and fresh replay. Reviews cover
       the original study reports.</p>
    {_models(runs)}
    <div class="drill">
      <h2>Evaluation attempts</h2>
      <p>Expand an attempt to inspect all six cases and both judge scores.</p>
      {"".join(details)}
    </div>"""


def _calibration(item):
    runs = item["runs"]
    label = _round_label(item)
    if not runs:
        return f'<p class="empty">{label} · No attempts recorded</p>'
    mean = _mean(runs)
    position = "Below" if mean < 4.5 else "Above" if mean > 5.5 else "In range"
    if any(run["status"] != "scored" for run in runs):
        position = "Incomplete"
    return f"""
    <details class="step">
      <summary>
        <span class="name">{label}<small>{_completion(runs)}</small></span>
        <span class="scale" aria-hidden="true"><i style="left:{10 * mean:.4f}%"></i></span>
        <span class="result"><b>{mean:.2f}</b> {position}</span>
      </summary>
      {_models(runs)}
      {_blocks(runs)}
    </details>"""


def render(data: dict) -> str:
    """Return a self-contained document, emitting only selected display fields."""
    evaluation = [r for r in data["rounds"] if r["phase"] == "evaluation"]
    calibration = [r for r in data["rounds"] if r["phase"] == "calibration"]
    template = Path(__file__).with_name("discovery.html").read_text(encoding="utf-8")
    return Template(template).substitute(
        evaluation=_evaluation(evaluation),
        calibration="".join(map(_calibration, calibration))
        or "<p>No calibration rounds recorded.</p>",
    )


def main():
    import argparse

    from aeroagentbench.evaluation import ROOT, read_json

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("summaries", nargs="+", type=Path)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(ROOT.resolve()):
        parser.error("Use a private output outside the repository")
    rounds = [read_json(path) for path in args.summaries]
    if len({item["level"] for item in rounds if item["phase"] == "evaluation"}) > 1:
        parser.error("Report different evaluation levels separately")
    with args.output.open("x", encoding="utf-8") as file:
        file.write(render({"rounds": rounds}))


if __name__ == "__main__":
    main()
