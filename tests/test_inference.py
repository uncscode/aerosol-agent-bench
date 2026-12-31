import json
import math
from pathlib import Path

import pytest

from aeroagentbench.inference import grade, validate_case

TASK = Path(__file__).resolve().parents[1] / "tasks/inference"
D, W, C = "dilution", "wall_loss", "coagulation"
DW, DC, WC, DWC = (f"{D}+{W}", f"{D}+{C}", f"{W}+{C}", f"{D}+{W}+{C}")
NUMBER_ONLY = {"number_fraction": 0.6}
UNCERTAIN = {
    "compatible": [D, W, C, DW, DC, WC, DWC],
    "status": "underdetermined",
    "coagulation": "possible",
    "kernel_identifiable": False,
}


@pytest.mark.parametrize(
    "name,models,verdict",
    [
        ("cases/01", [D, W, C, DW, DC, WC, DWC], "possible"),
        ("cases/02", [D], "excluded"),
        ("cases/03", [W, C, WC], "possible"),
        ("cases/04", [D, W, DW], "excluded"),
        ("cases/05", [C], "required"),
        ("cases/06", [W], "excluded"),
        ("cases/07", [DWC], "required"),
        ("cases/08", [DC, WC, DWC], "required"),
        ("replay", [DC], "required"),
    ],
)
def test_public_cases(name, models, verdict):
    case = json.loads((TASK / f"{name}.json").read_text())
    rows = {
        "compatible": models,
        "status": "supported" if len(models) == 1 else "underdetermined",
        "coagulation": verdict,
        "kernel_identifiable": False,
    }
    assert grade(case, rows) == {"passed": True, "errors": [], "max_relative_error": {}}
    assert not grade(case, rows | {"compatible": models[:-1]})["passed"]


def test_reject_overclaim_and_bad_results():
    for rows in (
        None,
        [],
        {},
        UNCERTAIN | {"extra": math.inf},
        UNCERTAIN | {"compatible": [D] * 7},
        UNCERTAIN | {"compatible": [[]] * 7},
        UNCERTAIN | {"compatible": "coagulation"},
        UNCERTAIN | {"status": "supported"},
        UNCERTAIN | {"coagulation": "required"},
        UNCERTAIN | {"coagulation": "excluded"},
        UNCERTAIN | {"kernel_identifiable": True},
        UNCERTAIN | {"kernel_identifiable": 0},
        UNCERTAIN | {"kernel_identifiable": math.nan},
    ):
        report = grade(NUMBER_ONLY, rows)
        assert not report["passed"] and report["errors"]
        json.dumps(report, allow_nan=False)


def test_exact_fraction_comparisons():
    case = {
        "number_fraction": 0.6,
        "mass_fraction": math.nextafter(0.6, 1),
        "tracer_fraction": 1,
    }
    rows = UNCERTAIN | {
        "compatible": [WC],
        "coagulation": "required",
        "status": "supported",
    }
    assert grade(case, rows)["passed"]
    assert not grade(case | {"mass_fraction": 0.6}, rows)["passed"]


def test_invalid_observations():
    for case in (
        None,
        [],
        {},
        {"number_fraction": 1},
        NUMBER_ONLY | {"other": 1},
        NUMBER_ONLY | {"mass_fraction": 0.599},
        NUMBER_ONLY | {"tracer_fraction": 0.599},
        NUMBER_ONLY | {"tracer_fraction": 0.9, "mass_fraction": 0.901},
    ):
        with pytest.raises(ValueError):
            validate_case(case)
    for key in ("number_fraction", "mass_fraction", "tracer_fraction"):
        for bad in (
            None,
            True,
            "0.7",
            [],
            1.001,
            math.nan,
            math.inf,
            0,
            -1,
            700,
            10**400,
        ):
            with pytest.raises(ValueError):
                validate_case(NUMBER_ONLY | {key: bad})


def test_prompt_fields():
    template = (TASK / "prompt.md").read_text()
    prompt = template.format(workspace="/work", python="/python", command="run-it")
    assert all(value in prompt for value in ("/work", "/python", "run-it"))
