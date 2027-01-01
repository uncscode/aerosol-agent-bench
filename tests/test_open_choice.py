"""Audited open-choice attribution and offline presentation."""

import json

import pytest

from problems.catalog import matrix
from problems.methods import attribution
from reports.matrix import render


def test_calls_and_imports_do_not_imply_contribution():
    case = {
        "review": True,
        "calls": ["PySDM.trivia.a", "particula.dynamics.b", "pyrcel.thermo.c"],
    }
    with pytest.raises(ValueError, match="contributing"):
        attribution(case, ["extension", "Fit"], "open")
    for packages in (["pypartmc"], ["pyrcel", "pyrcel"], [], ["unknown"]):
        with pytest.raises(ValueError):
            attribution(case, ["extension", "Fit", packages], "open")
    audit = attribution(case, ["extension", "Fit", ["pysdm", "particula"]], "open")
    assert audit["packages"] == ["particula", "pysdm"]
    assert len(audit["calls"]) == 3
    for method in ("hand", "unverified"):
        assert not attribution(case, [method, "No verified contribution"], "open")[
            "packages"
        ]
        with pytest.raises(ValueError):
            attribution(case, [method, "Unused", ["pysdm"]], "open")
    assert not attribution({**case, "review": False}, None, "open")["packages"]
    assert attribution(case, ["direct", "Confirmed"], "pyrcel")["packages"] == [
        "pyrcel"
    ]


def test_dashboard_astra_only_requires_all_six_conditions_and_handles_mixed_calls():
    rows = []
    for run in matrix(27, astra_only=True, multistep=True).values():
        for key in run["problems"]:
            rows.append(
                {
                    **run,
                    "id": key,
                    "score": 7.5,
                    "reviews": [1, 0.75],
                    "replay": 1,
                    "speed": 0,
                    "executed_model": "gpt-6.3-astra",
                    "elapsed_s": 240,
                    "science": 3.25,
                    "method": "extension",
                    "stages": {"baseline": 1, "followup": 0.7},
                    "packages": ["particula", "pyrcel"],
                    "calls": ["particula.x", "pyrcel.y", "pyrcel.</script>"],
                    "status": "scored",
                    "explanation": "withheld text",
                }
            )
    html = render(rows, astra_only=True)
    assert "withheld text" not in html and "pyrcel.</script>" not in html
    data = json.loads(html.split('id="data">')[1].split("</script>")[0])
    assert data["models"] == {"astra": "Astra"}
    assert data["multistep"]
    assert len(data["rows"]) == 300
    assert all(
        r["packages"] == ["particula", "pyrcel"]
        for r in data["rows"]
        if r["arm"] == "open"
    )
    assert "Which packages contributed?" in html
    rows[0].update(status="timeout", score=0, replay=0, science=0)
    page = render(rows, astra_only=True)
    payload = json.loads(page.split('id="data">')[1].split("</script>")[0])
    assert payload["rows"][0]["stages"] == {}
    assert payload["rows"][0]["score"] == 0
    assert payload["rows"][1]["stages"] == {"baseline": 1, "followup": 0.7}
    with pytest.raises(ValueError):
        render(rows[:-1], astra_only=True)
    with pytest.raises(ValueError):
        render(rows)
    rows[0]["stages"] = {}
    with pytest.raises(ValueError, match="combine"):
        render(rows, astra_only=True)
