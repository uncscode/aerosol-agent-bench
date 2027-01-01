"""Public synthetic discovery reports with one fixed noise level."""

import json

import pytest

from problems.catalog import matrix
from reports.matrix import render


@pytest.fixture
def records():
    return [
        {
            **run,
            "id": key,
            "sigma": 0.18,
            "stages": {"deterministic": 1, "pair": 0.5, "forecast": 0.25},
            "status": "scored",
            "score": 5.25,
            "science": 3.125,
            "reviews": [1, 0.5],
            "replay": 1,
            "speed": 0,
            "elapsed_s": 250,
            "method": "hand",
            "executed_model": "gpt-6.3-astra",
        }
        for run in matrix(12, astra_only=True, multistep=True).values()
        for key in run["problems"]
    ]


def test_discovery_diagnostics_exclude_unmeasured_results(records):
    for row in records[:10]:
        row.update(
            status="timeout",
            elapsed_s=601,
            score=0,
            science=0,
            reviews=[],
            replay=0,
            method="unverified",
            stages=dict.fromkeys(row["stages"], 0),
        )
    html = render(records, astra_only=True)
    data = json.loads(html.split('id="data">')[1].split("</script>")[0])
    assert data["multistep"] and data["sigma"] == 0.18
    assert len(data["rows"]) == 300
    assert all(r["stages"] == {} and r["score"] == 0 for r in data["rows"][:10])
    assert data["rows"][10]["stages"] == records[10]["stages"]
    assert data["rows"][10]["reviews"] == [1, 0.5]
    assert "Which packages contributed?" in html
    assert "Forecast skill" in html and "Science / 7.5" in html


def test_discovery_rejects_mixed_protocols(records):
    records[0]["sigma"] = 0.25
    with pytest.raises(ValueError, match="combine"):
        render(records, astra_only=True)
    del records[0]["sigma"]
    records[0]["stages"] = {"baseline": 1, "followup": 0}
    with pytest.raises(ValueError, match="combine"):
        render(records, astra_only=True)


@pytest.mark.parametrize("sigma", [0, -0.2, float("inf"), True])
def test_invalid_noise(records, sigma):
    records[0]["sigma"] = sigma
    with pytest.raises(ValueError, match="noise"):
        render(records, astra_only=True)


def test_discovery_requires_all_three_diagnostics(records):
    del records[0]["stages"]["pair"]
    with pytest.raises(ValueError, match="diagnostics"):
        render(records, astra_only=True)


def test_audit_only_displays_for_complete_discovery(records):
    audit = {
        "distinct_chambers": 100,
        "noiseless_verified": 100,
        "truth_in_95pct_set": 96,
        "truth_rank_counts": {1: 57, 2: 43},
        "attempt_choices": {"best_and_true": 342, "best_but_misled": 258},
    }
    html = render(records, astra_only=True, recovery=audit)
    payload = json.loads(html.split('id="data">')[1].split("</script>")[0])
    assert payload["recovery"]["truth_rank_counts"]["1"] == 57
    assert "True pair in the 95% credible set" in html
    for row in records:
        del row["sigma"]
        row["stages"] = {}
    with pytest.raises(ValueError, match="Recovery audit"):
        render(records, astra_only=True, recovery=audit)
