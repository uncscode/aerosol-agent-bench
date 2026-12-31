"""Only synthetic, public pilot data."""

import pytest

from aeroagentbench.evaluation import digest, write_json
from comparison.pilot import ARMS, IDS, SCHEMA
from reports.paired import method_audit, paired, render
from studies import MODELS


def test_audit_requires_intact_sources_and_replayed_package(tmp_path):
    arm = "particula"
    folder = tmp_path / arm
    folder.mkdir()
    code = folder / "solution.py"
    code.write_text("pass")
    grade = tmp_path / "grades" / arm
    grade.mkdir(parents=True)
    run = {"status": "scored", "used": False, "cases": [{"reproducibility": 1}]}
    assert method_audit(tmp_path, arm, run) == "unverified"
    files = {"solution.py": digest(code)}
    write_json(grade / "grade.json", {"files": files})
    write_json(tmp_path / "summary.json", {})
    write_json(
        tmp_path / "method-audit.json",
        {
            "summary": digest(tmp_path / "summary.json"),
            "arms": {
                arm: {
                    "method": "extension",
                    "reason": "External optimization",
                    "files": files,
                }
            },
        },
    )
    with pytest.raises(ValueError, match="Missing package"):
        method_audit(tmp_path, arm, run)
    run["used"] = True
    assert method_audit(tmp_path, arm, run) == "extension"
    code.write_text("changed")
    with pytest.raises(ValueError, match="Changed method"):
        method_audit(tmp_path, arm, run)


def test_matched_report_rejects_mixed_protocols(tmp_path):
    plan = {"seeds": [2, 4], "level": None, "schema": SCHEMA}
    runs = [
        {
            "condition": name,
            "status": "scored",
            "elapsed_s": 60,
            "first_native_s": None,
            "cases": [
                {"id": i, "reproducibility": 1, "science": 4, "package": 0, "common": 8}
                for i in IDS
            ],
        }
        for name in ARMS.values()
    ]
    source = tmp_path / "astra"
    other = tmp_path / "nemotron"
    source.mkdir()
    other.mkdir()
    write_json(source / "plan.json", {**plan, "model": "astra"})
    link = digest(source / "plan.json")
    write_json(other / "plan.json", {**plan, "model": "nemotron", "paired_plan": link})
    for folder in [source, other]:
        write_json(
            folder / "summary.json",
            {
                "schema": SCHEMA,
                "model": MODELS[folder.name],
                "paired_plan": link,
                "runs": runs,
            },
        )
    rows = paired(source, other)
    assert len(rows) == 6 and rows[0][1]["scaled"] == 10
    assert "SI units" in render([("Pilot", rows)])
    (other / "plan.json").write_text(
        (other / "plan.json").read_text().replace(SCHEMA, "old")
    )
    with pytest.raises(ValueError, match="Unmatched"):
        paired(source, other)
