"""Private paired report for the forward and inverse activation experiments."""

from html import escape
from pathlib import Path
from statistics import mean

from aeroagentbench.evaluation import ROOT, digest, read_json
from comparison.pilot import ARMS, IDS, PACKAGES, SCHEMA
from problems.methods import LABELS
from studies import MODELS


def method_audit(root, arm, run):
    path = root / "method-audit.json"
    if not path.exists():
        return "unverified"
    audit = read_json(path)
    entry = audit["arms"][arm]
    grade = read_json(root / "grades" / arm / "grade.json")
    if (
        audit["summary"] != digest(root / "summary.json")
        or grade["files"] != entry["files"]
        or not entry["reason"].strip()
        or any(digest(root / arm / k) != v for k, v in entry["files"].items())
    ):
        raise ValueError("Changed method evidence")
    method = entry["method"]
    if method not in LABELS or (run["status"] != "scored" and method != "unverified"):
        raise ValueError("Invalid method classification")
    if method in ("extension", "direct") and (
        not run["used"] or not all(c["reproducibility"] for c in run["cases"])
    ):
        raise ValueError("Missing package or replay evidence")
    return method


def paired(source, comparison):
    old = read_json(source / "summary.json")
    new = read_json(comparison / "summary.json")
    plan = read_json(source / "plan.json")
    other = read_json(comparison / "plan.json")
    if (
        new.get("paired_plan") != digest(source / "plan.json")
        or other.get("paired_plan") != new["paired_plan"]
        or plan["seeds"] != other["seeds"]
        or plan.get("level") != other["level"]
        or old.get("level") != plan.get("level")
        or new.get("level") != other["level"]
        or plan.get("schema") not in (None, SCHEMA)
        or any(rec.get("schema") != plan.get("schema") for rec in (other, old, new))
        or plan.get("model", "astra") != "astra"
        or other.get("model") != "nemotron"
        or new["model"] != MODELS["nemotron"]
        or old.get("model", "Astra") != "Astra"
    ):
        raise ValueError("Unmatched experiment")
    for record in [old, new]:
        if sorted(run["condition"] for run in record["runs"]) != sorted(ARMS.values()):
            raise ValueError("Missing conditions")
        for r in record["runs"]:
            if [c["id"] for c in r["cases"]] != list(IDS):
                raise ValueError("Missing studies")
    rows = []
    for arm, name in ARMS.items():
        pair = []
        for record in (old, new):
            run = next(r for r in record["runs"] if r["condition"] == name)
            cases = run["cases"]
            pair.append(
                {
                    "schema": plan.get("schema"),
                    "method": method_audit(
                        source if record is old else comparison, arm, run
                    ),
                    "scaled": mean(c["common"] for c in cases) * 1.25,
                    "science": mean(c["science"] for c in cases),
                    "status": run["status"],
                    "replay": sum(c["reproducibility"] for c in cases),
                    "native": mean(c["package"] for c in cases)
                    if name in PACKAGES.values()
                    else None,
                    "elapsed": run["elapsed_s"],
                    "first": run["first_native_s"],
                }
            )
        rows.append((name, *pair))
    return rows


def render(groups):
    schemas = {item[1]["schema"] for _, rows in groups for item in rows}
    if len(schemas) != 1:
        raise ValueError("Use the same units across paired studies")
    units = (
        "All packets use SI units and dimensionless fractions."
        if SCHEMA in schemas
        else "These historical packets retain their original nm, percent and cm⁻³ units."
    )
    html = (
        """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AeroAgentBench | Matched package runs</title>
<style>body{font:16px/1.5 system-ui;color:#132f40;background:#f3f6f9;max-width:1060px;margin:3vw auto;padding:0 3vw}
h1{line-height:1.2}h2{margin-bottom:6px}p{max-width:80ch;color:#405b70}
section{background:white;border-radius:16px;border:1px solid #d9e2ea;margin:18px 0;padding:20px;overflow:auto}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{font-size:14px;text-align:right;padding:8px;border-bottom:1px solid #eef1f5}th:first-child,td:first-child{text-align:left}
span{display:inline-block;width:88px;background:#f0f3f9;margin-right:10px}i{display:block;height:10px}
summary{cursor:pointer;font-weight:600;margin-top:18px}b{color:#18655d}</style>
<body><b>AEROAGENTBENCH · PAIRED PILOT</b><h1>Astra and Nemotron on matched aerosol studies</h1>
<p>One session per task and condition per configuration. Six problems share a script.
The same eight points are scaled to ten. Native execution is listed separately.
Astra ran on Codex. OpenCode was asked for Nemotron 3.5 Lightning Free.
An unreported route cannot establish the executed model. Harnesses differ.
No package installation time is charged. """
        + units
        + "</p>"
    )
    for title, rows in groups:
        html += f"<section><h2>{escape(title)}</h2><p>Mean across conditions · Astra <b>{mean(r[1]['scaled'] for r in rows):.2f}</b> · Nemotron <b>{mean(r[2]['scaled'] for r in rows):.2f}</b></p>"
        html += "<table><tr><th>Condition</th><th>Astra / 10</th><th>Nemotron / 10</th><th>Gap (A − N)</th><th>Astra time</th><th>Nemotron time</th></tr>"
        detail = "<details><summary>Science, replay and native execution</summary><table><tr><th>Condition</th><th>Configuration</th><th>Outcome</th><th>Science / 4</th><th>Replayed / 6</th><th>Native / 2</th><th>First call</th></tr>"

        def seconds(x):
            return "—" if x is None else f"{x:.1f} s"

        for name, a, b in rows:
            html += f"<tr><td>{escape(name)}</td>"
            for r, label, color in [
                (a, "Astra", "#147d76"),
                (b, "Nemotron", "#7255be"),
            ]:
                val = r["scaled"]
                html += f'<td><span><i style="width:{10 * val:.2f}%;background:{color}"></i></span>{val:.2f}</td>'
                native = "N/A" if r["native"] is None else f"{r['native']:.2f}"
                detail += f"<tr><td>{escape(name)}</td><td>{label}</td><td>{escape(r['status'])}</td><td>{r['science']:.2f}</td><td>{r['replay']}</td><td>{native}</td><td>{seconds(r['first'])}</td></tr>"
            html += f"""<td>{a["scaled"] - b["scaled"]:+.2f}</td><td>{seconds(a["elapsed"])}</td><td>{seconds(b["elapsed"])}</td></tr>"""
        html += "</table>" + detail + "</table></details>"
        html += "<h3>Score by calculation method</h3><table><tr><th>Method</th><th>Astra / 10</th><th>Sessions</th><th>Nemotron / 10</th><th>Sessions</th></tr>"
        for method, label in LABELS.items():
            html += f"<tr><td>{label}</td>"
            for i in (1, 2):
                scores = [r[i]["scaled"] for r in rows if r[i]["method"] == method]
                value = (
                    f"{mean(scores):.2f}" if scores and method != "unverified" else "—"
                )
                html += f"<td>{value}</td><td>{len(scores)}</td>"
            html += "</tr>"
        html += "</table></section>"
    return (
        html
        + """<p>Methods were classified after source and replay review. Direct calls return the requested peaks.
    Extensions add fitting or optimization to package calculations. Handwritten solutions implement
    the physics independently. These descriptive groups contain different problems or tools.
    A dash means no attributable score.</p><p>Failures and timeouts stay in the denominator. A missing timestamp is shown as a dash.
    A scored submission can earn partial credit even when replay fails.
    Trusted local sessions use a shared environment without isolation. Each configuration had two independent Astra reviewers.</p></body></html>"""
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("forward", nargs=2, type=Path)
    parser.add_argument("inverse", nargs=2, type=Path)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(ROOT.resolve()):
        parser.error("Use private output outside the repository")
    groups = [
        ("Activation thresholds", paired(*args.forward)),
        ("Noisy coating inference", paired(*args.inverse)),
    ]
    with args.output.open("x") as f:
        f.write(render(groups))
