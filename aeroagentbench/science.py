"""Independent analytical judge for well-mixed chamber dilution."""

import math
import sys
from decimal import Decimal
from itertools import pairwise

_TOLERANCE = {"number_m3": 1e-6, "tracer_kg_m3": 1e-6, "mass_kg": 1e-10}


def _finite(value: object) -> bool:
    # The bounds also reject integers too large to convert to a float.
    return type(value) in (int, float) and abs(value) <= sys.float_info.max


def validate_case(case: dict) -> None:
    """Reject invalid initial conditions and interval schedules."""
    if not isinstance(case, dict):
        raise ValueError("case must be an object")  # noqa: TRY004
    initial = ("chamber_m3", "sample_m3", *_TOLERANCE)
    if case.keys() - {*initial, "times_s", "flows_m3_s"}:
        raise ValueError("unknown dilution input")
    for key in initial:
        if not _finite(case.get(key)) or case[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")

    times = case.get("times_s")
    flows = case.get("flows_m3_s")
    if not isinstance(times, list) or len(times) < 2 or not all(map(_finite, times)):
        raise ValueError("times_s must contain at least two finite times")
    if times[0] != 0 or any(a >= b for a, b in pairwise(times)):
        raise ValueError("times_s must start at zero and increase strictly")
    if not isinstance(flows, list) or len(flows) != len(times) - 1:
        raise ValueError("flows_m3_s must have one flow per interval")
    if any(not _finite(flow) or flow < 0 for flow in flows):
        raise ValueError("flows_m3_s must be nonnegative and finite")


def reference(case: dict) -> list[dict]:
    """Integrate the piecewise constant air exchange rate Q/V over seconds."""
    validate_case(case)
    times = case["times_s"]
    rows = []
    # Keep intermediate volumes and dilution factors in range until scaling.
    exposure = Decimal(0)
    volume = Decimal(case["chamber_m3"])
    for i, time in enumerate(times):
        if i:
            flow = Decimal(case["flows_m3_s"][i - 1])
            duration = Decimal(time) - Decimal(times[i - 1])
            exposure += flow * duration / volume
        fraction = (-exposure).exp()
        rows.append(
            {
                "time_s": time,
                "number_m3": float(Decimal(case["number_m3"]) * fraction),
                "tracer_kg_m3": float(Decimal(case["tracer_kg_m3"]) * fraction),
                "mass_kg": case["mass_kg"],
            }
        )
    return rows


def _relative_error(actual: float, expected: float) -> float:
    if actual == expected:
        return 0.0
    return abs(actual - expected) / abs(expected) if expected else math.inf


def grade(case: dict, rows: object) -> dict:
    """Grade a JSON submission. Unavailable or unbounded maxima serialize as null."""
    expected = reference(case)
    errors = []
    maxima = dict.fromkeys(_TOLERANCE)
    if not isinstance(rows, list) or len(rows) != len(expected):
        errors.append(f"expected a list of {len(expected)} rows")
    else:
        for i, (row, target) in enumerate(zip(rows, expected)):
            if not isinstance(row, dict) or row.keys() != target.keys():
                errors.append(f"row {i} must contain exactly {', '.join(target)}")
                continue
            for key, value in row.items():
                if not _finite(value):
                    errors.append(f"row {i} {key} must be a finite number")
            if row["time_s"] != target["time_s"]:
                errors.append(f"row {i} time_s must equal {target['time_s']}")

    if not errors:
        for key, tolerance in _TOLERANCE.items():
            worst = max(
                _relative_error(row[key], target[key])
                for row, target in zip(rows, expected)
            )
            if worst > tolerance:
                errors.append(f"{key} exceeds relative tolerance {tolerance:g}")
            if key == "mass_kg":
                drift = max(_relative_error(row[key], rows[0][key]) for row in rows)
                if drift > tolerance:
                    errors.append("mass_kg changed relative to the first row")
                worst = max(worst, drift)
            maxima[key] = worst if math.isfinite(worst) else None

    return {"passed": not errors, "errors": errors, "max_relative_error": maxima}
