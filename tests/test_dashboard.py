"""Exercise the private dashboard builder with synthetic records only."""

import json

import pytest

from aeroagentbench.__main__ import main
from reports.dashboard import build, collect, timing


def test_snapshot_uses_summary_and_escapes_values(tmp_path):
    root = tmp_path / "batch"
    assert main(["suite", "prepare", str(root), "--case", "inference-01"]) == 0
    assert '"status": "pending"' in build(root).read_text()
    assert (
        main(
            [
                "suite",
                "record",
                str(root),
                "inference-01-r001",
                "--thread",
                "private-id",
                "--model",
                "</script>untrusted",
                "--elapsed",
                "11",
                "--outcome",
                "no_submission",
            ]
        )
        == 0
    )
    target = build(root)
    assert target.stat().st_mode & 0o077 == 0
    html = target.read_text()
    assert '"status": "no_submission"' in html
    assert "private-id" not in html
    assert "</script>untrusted" not in html
    assert r"\u003c/script>untrusted" in html
    assert "__SUITE_DATA__" not in html
    plan = root / "plan.json"
    data = json.loads(plan.read_text())
    plan.write_text(json.dumps(data | {"kind": "smoke"}))
    with pytest.raises(ValueError, match="agent suite"):
        build(root)
    assert target.read_text() == html


def test_matching_timestamps_only():
    meta = {"thread": "t", "executed_model": "model", "elapsed_s": 60}
    times = {
        "startedAt": "2026-01-01T00:00:00Z",
        "completedAt": "2026-01-01T00:01:00Z",
        "thread": "t",
        "key": "example",
        "executedModel": "model",
    }
    assert timing(meta, times, "example") == 1767225600
    for key in times:
        assert timing(meta, times | {key: "bad"}, "example") is None
    assert timing(meta | {"elapsed_s": 59}, times, "example") is None


def test_collect_only_reviewed_evidence(tmp_path):
    (tmp_path / "run.json").write_text('{"thread": "private-id"}')
    (tmp_path / "telemetry.json").write_text("{")
    judgment = tmp_path / "judgment"
    judgment.mkdir()
    (judgment / "report.json").write_text(
        json.dumps(
            {
                "automated_passed": True,
                "replays": [
                    {
                        "passed": True,
                        "elapsed_s": 1,
                        "errors": [],
                        "native_passed": True,
                    }
                ],
            }
        )
    )
    (judgment / "review.json").write_text('{"notes":"check","scientific_passed":true}')
    row = {"case_id": "dilution-01", "status": "unassisted"}
    reviewed = collect(tmp_path, row)
    assert reviewed["auto"] and reviewed["scientific"]
    assert reviewed["replays"][0]["native"]
    assert reviewed["note"] == "check"
    assert reviewed["start"] is None
    assert "thread" not in reviewed
    assert not collect(tmp_path, row | {"status": "infra_error"})["auto"]
    assert "auto" not in collect(tmp_path, row | {"status": "invalid"})
