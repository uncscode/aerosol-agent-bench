"""Render the private activation pilot as a standalone, offline report."""

import argparse
from html import escape
from pathlib import Path
from statistics import mean

from aeroagentbench.evaluation import read_json
from comparison.pilot import ARMS, IDS, PACKAGES

HEADER = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AeroAgentBench · Activation pilot</title>
<style>
body{background:#f4f7fa;color:#153144;font:16px/1.5 system-ui;margin:auto;max-width:1060px;padding:4vw}
h1{font-size:clamp(28px,4vw,42px);line-height:1.1;margin:14px 0}
small{font-weight:700;letter-spacing:.09em;color:#116d66}
p{max-width:82ch;color:#455f70}
section,details{border:1px solid #d8e2eb;border-radius:14px;background:white;margin:10px 0;padding:16px;overflow:auto}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{text-align:right;padding:10px;border-bottom:1px solid #edf0f4}td:first-child,th:first-child{text-align:left}
th{font-size:13px;color:#455f70}summary{cursor:pointer;font-weight:600}
meter{width:110px;margin-right:12px;vertical-align:middle}
</style><body><small>AEROAGENTBENCH &nbsp; / &nbsp; PACKAGE DISCOVERY</small>
<h1>Which particles can activate?</h1>
<p>Astra on Codex · Six matched studies and one fresh replay per condition.
Each condition has one timed session. Use this pilot to check feasibility.
It cannot establish a package ranking.</p>
<section><table><thead><tr><th>Condition</th><th>Common / 8</th><th>Science / 4</th>
<th>Native / 2</th><th>Assigned / 10</th><th>First call</th><th>Session</th></tr></thead><tbody>"""


def number(value):
    return "N/A" if value is None else f"{value:.2f}"


def duration(seconds):
    return "—" if seconds is None else f"{seconds:.1f} s"


def render(data):
    runs = data["runs"]
    if sorted(r["condition"] for r in runs) != sorted(ARMS.values()):
        raise ValueError("Expected one run per condition")
    rows = []
    details = []
    for run in runs:
        name = run["condition"]
        cases = run["cases"]
        if [c["id"] for c in cases] != list(IDS):
            raise ValueError("Expected all six studies in order")
        named = name in PACKAGES.values()
        for c in cases:
            if not 0 <= c["common"] <= 8 or (named and not 0 <= c["package"] <= 2):
                raise ValueError("Invalid score")
            if not named and (c["total"] is not None or c["package"] is not None):
                raise ValueError("Package-neutral scores must omit native credit")
        common = mean(c["common"] for c in cases)
        science = mean(c["science"] for c in cases)
        native = mean(c["package"] for c in cases) if named else None
        total = mean(c["total"] for c in cases) if named else None
        rows.append(f"""<tr><td>{escape(name)}</td>
        <td><meter min="0" max="8" value="{common}"></meter><strong>{common:.2f}</strong></td>
        <td>{science:.2f}</td><td>{number(native)}</td><td>{number(total)}</td>
        <td>{duration(run["first_native_s"])}</td><td>{duration(run["elapsed_s"])}</td></tr>""")
        imports = escape(", ".join(run["used"]) or "none observed")
        detail = f"""<details><summary>{escape(name)} · {escape(run["status"])}</summary>
        <p>Monitored domain imports during replay — {imports}</p>
        <table><tr><th>Study</th><th>Science</th><th>Judge A</th><th>Judge B</th>
        <th>Replay</th><th>Speed</th><th>Common</th><th>Native</th><th>Assigned</th></tr>"""
        for c in cases:
            detail += (
                f"<tr><td>{c['id']}</td>"
                + "".join(
                    f"<td>{number(c[f])}</td>"
                    for f in (
                        "science",
                        "review_a",
                        "review_b",
                        "reproducibility",
                        "efficiency",
                        "common",
                        "package",
                        "total",
                    )
                )
                + "</tr>"
            )
        details.append(detail + "</table></details>")
    return (
        HEADER
        + "".join(rows)
        + """</tbody></table></section>
    <p>Compare conditions on the eight common points. Only named packages can earn two
    more points for verified native use. A dash indicates no observed timestamp.
    First call includes probes. Session time includes setup and tools. Over 600 s earns zero.</p>
    <h2>Study scores</h2><p>Two independent reviewers each contribute up to one point.
    Speed credit requires complete scientific accuracy and reproducibility.</p>"""
        + "".join(details)
        + """
    <p>Local virtual environment without agent isolation. PyCHAM is outside this pilot
    pending verification of comparable physics. No score is assigned to it.</p></body></html>"""
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    html = render(read_json(root / "summary.json"))
    with (root / "dashboard.html").open("x") as stream:
        stream.write(html)
