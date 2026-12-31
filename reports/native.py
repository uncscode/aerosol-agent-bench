"""Render timed native Particula score summaries as a private offline report."""

import argparse
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from statistics import fmean
from string import Template

LIMIT = 600
COMPONENTS = (
    ("science", "Science", 4),
    ("discovery", "Discovery", 2),
    ("native", "Native", 2),
    ("reproducibility", "Reproducibility", 1),
    ("efficiency", "Efficiency", 1),
)


def _text(value):
    return escape(str(value))


def _groups(runs, key):
    groups = defaultdict(list)
    for run in runs:
        groups[run[key]].append(run)
    return groups


def _status(run):
    elapsed = run["elapsed_s"]
    if elapsed is not None and elapsed > LIMIT:
        return "timeout"
    return run["status"]


def _points(run, field="score"):
    if _status(run) != "scored":
        return 0.0
    return fmean(case[field] for case in run["cases"])


def _mean(runs, field="score"):
    return fmean(_points(run, field) for run in runs)


def _gap(case):
    return abs(case["review_a"] - case["review_b"])


def _counts(runs):
    counts = Counter(map(_status, runs))
    timeouts = counts["timeout"]
    return (
        f"{counts['scored']} / {len(runs)} scored · "
        f"{counts['failed']} failed · {timeouts} timeout{'s' if timeouts != 1 else ''}"
    )


def _seconds(value):
    return "Unavailable" if value is None else f"{value:.1f} s"


def _timing(runs, field):
    observed = [run[field] for run in runs if run[field] is not None]
    value = _seconds(fmean(observed)) if observed else "—"
    return f"<b>{value}</b> <small>{len(runs) - len(observed)} missing</small>"


def _model(name, runs):
    gaps = [_gap(c) for r in runs if _status(r) == "scored" for c in r["cases"]]
    gap = f"{fmean(gaps):.2f}" if gaps else "—"
    unconfirmed = sum(r["executed_model"] is None for r in runs)
    warning = (
        f'<p class="warning">Execution model unconfirmed for {unconfirmed} '
        f"of {len(runs)} attempts.</p>"
        if unconfirmed
        else ""
    )
    segments, legend = [], []
    for key, label, maximum in COMPONENTS:
        points = _mean(runs, key)
        segments.append(f'<i class="{key}" style="width:{10 * points:.4f}%"></i>')
        legend.append(
            f'<span><i class="{key}"></i>{label} <b>{points:.2f}</b> / {maximum}</span>'
        )
    return f"""
    <article>
      <div class="heading">
        <div><h3>{_text(name)}</h3><p>{_counts(runs)}</p></div>
        <span class="total"><strong>{_mean(runs):.2f}</strong> / 10</span>
      </div>
      <div class="stack" aria-hidden="true">{"".join(segments)}</div>
      <div class="legend">{"".join(legend)}</div>
      <div class="metrics">
        <span>Mean elapsed {_timing(runs, "elapsed_s")}</span>
        <span>Mean first native {_timing(runs, "first_native_s")}</span>
        <span>Mean judge gap <b>{gap}</b></span>
      </div>
      {warning}
    </article>"""


def _models(runs):
    return "".join(
        _model(name, group) for name, group in _groups(runs, "model").items()
    )


def _case_row(case, scored):
    if scored:
        cells = "".join(f"<td>{case[key]:.2f}</td>" for key, _, _ in COMPONENTS)
        cells += (
            f"<td>{case['review_a']:.2f}</td><td>{case['review_b']:.2f}</td>"
            f"<td>{_gap(case):.2f}</td><td>{case['score']:.2f}</td>"
        )
    else:
        cells = '<td colspan="8">No score or review</td><td>0.00</td>'
    return f'<tr><th scope="row">{_text(case["id"])}</th>{cells}</tr>'


def _timeline(elapsed, first):
    bar = marker = ""
    if elapsed is not None:
        width = min(elapsed / LIMIT, 1) * 100
        bar = f'<i style="width:{width:.4f}%"></i>'
    if first is not None:
        left = min(first / LIMIT, 1) * 100
        marker = f'<i class="dot" style="left:{left:.4f}%"></i>'
    return f'<span class="timeline" aria-hidden="true">{bar}{marker}</span>'


def _attempt(run):
    status = _status(run)
    elapsed, first = run["elapsed_s"], run["first_native_s"]
    executed = run["executed_model"]
    execution = "Unconfirmed" if executed is None else _text(executed)
    note = ""
    if elapsed is not None and elapsed > LIMIT:
        note = f" · Over {LIMIT} s limit"
        if run["status"] != status:
            note += f" (reported as {_text(run['status'])})"
    headers = "".join(f"<th>{label}</th>" for _, label, _ in COMPONENTS)
    rows = "".join(_case_row(c, status == "scored") for c in run["cases"])
    return f"""
    <details class="attempt">
      <summary>
        <span class="name">{_text(run["model"])} <small>{_text(run["id"])}</small></span>
        <span class="status {_text(status)}">{_text(status.capitalize())}</span>
        <span class="clock">
          <span>First native <b>{_seconds(first)}</b></span>
          <span>Completion <b>{_seconds(elapsed)}</b></span>
          {_timeline(elapsed, first)}
        </span>
        <b class="points">{_points(run):.2f} / 10</b>
      </summary>
      <p>Provider <b>{_text(run["provider"])}</b> · Executed model <b>{execution}</b>{note}</p>
      <div class="scroll" tabindex="0" role="region" aria-label="Case scores">
        <table>
          <thead><tr><th>Case</th>{headers}<th>Judge A</th><th>Judge B</th>
            <th>Gap</th><th>Total</th></tr></thead>
          <tbody>{rows}</tbody>
        </table>
      </div>
    </details>"""


def _blocks(runs):
    parts = []
    for block, group in sorted(_groups(runs, "block").items()):
        parts.append(f"<h4>Block {_text(block)}</h4>")
        parts.extend(map(_attempt, group))
    return "".join(parts)


def _label(item):
    return f"{_text(item['label'])} · Level {_text(item['level'])}"


def _evaluation(rounds):
    runs = [r for item in rounds for r in item["runs"]]
    if not runs:
        return "<p>No evaluation attempts recorded.</p>"
    attempts = "".join(
        f"<h3>{_label(item)}</h3>{_blocks(item['runs'])}"
        for item in rounds
        if item["runs"]
    )
    return f"""
    {_models(runs)}
    <div class="runs">
      <div class="heading"><h2>Evaluation attempts</h2><p>{_counts(runs)}</p></div>
      <p>Expand a run for execution details, six case scores and both judges.</p>
      {attempts}
    </div>"""


def _calibration(item):
    runs = item["runs"]
    if not runs:
        return f'<p class="empty">{_label(item)} · No attempts recorded</p>'
    mean = _mean(runs)
    if any(_status(run) != "scored" for run in runs):
        result = "Incomplete"
    else:
        result = "Below" if mean < 4.5 else "Above" if mean > 5.5 else "In range"
    return f"""
    <details class="step">
      <summary>
        <span class="name">{_label(item)}<small>{_counts(runs)}</small></span>
        <span class="scale" aria-hidden="true">
          <i class="dot" style="left:{10 * mean:.4f}%"></i>
        </span>
        <span class="result"><b>{mean:.2f}</b> {result}</span>
      </summary>
      {_models(runs)}
      {_blocks(runs)}
    </details>"""


def render(data: dict) -> str:
    """Return a standalone HTML report containing only selected summary fields."""
    rounds = data["rounds"]
    evaluation = [item for item in rounds if item["phase"] == "evaluation"]
    calibration = [item for item in rounds if item["phase"] == "calibration"]
    if len({item["level"] for item in evaluation}) > 1:
        raise ValueError("Report different evaluation levels separately")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    return Template(template).substitute(
        limit=LIMIT,
        evaluation=_evaluation(evaluation),
        calibration="".join(map(_calibration, calibration))
        or "<p>No calibration rounds recorded.</p>",
    )


def main():
    from aeroagentbench.evaluation import ROOT, read_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("summaries", nargs="+", type=Path)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(ROOT.resolve()):
        parser.error("Use a private output outside the repository")
    try:
        html = render({"rounds": [read_json(path) for path in args.summaries]})
        with args.output.open("x", encoding="utf-8") as file:
            file.write(html)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
