"""Independent analytical judge for well-mixed chamber dilution."""

import math
import sys
from decimal import Decimal
from itertools import pairwise

_TOLERANCE = {"number_cm3": 1e-6, "tracer_ug_m3": 1e-6, "mass_kg": 1e-10}


def _finite(value: object) -> bool:
    # The bounds also reject integers too large to convert to a float.
    return type(value) in (int, float) and abs(value) <= sys.float_info.max


def validate_case(case: dict) -> None:
    """Reject invalid initial conditions and interval schedules."""
    if not isinstance(case, dict):
        raise ValueError("case must be an object")  # noqa: TRY004
    for key in ("chamber_l", "sample_l", *_TOLERANCE):
        if not _finite(case.get(key)) or case[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")

    times = case.get("times_min")
    flows = case.get("flows_l_min")
    if not isinstance(times, list) or len(times) < 2 or not all(map(_finite, times)):
        raise ValueError("times_min must contain at least two finite times")
    if times[0] != 0 or any(a >= b for a, b in pairwise(times)):
        raise ValueError("times_min must start at zero and increase strictly")
    if not isinstance(flows, list) or len(flows) != len(times) - 1:
        raise ValueError("flows_l_min must have one flow per interval")
    if any(not _finite(flow) or flow < 0 for flow in flows):
        raise ValueError("flows_l_min must be nonnegative and finite")


def reference(case: dict) -> list[dict]:
    """Integrate the piecewise constant air exchange rate Q/V in minutes."""
    validate_case(case)
    times = case["times_min"]
    rows = []
    # Keep intermediate volumes and dilution factors in range until scaling.
    exposure = Decimal(0)
    volume = Decimal(case["chamber_l"])
    for i, time in enumerate(times):
        if i:
            flow = Decimal(case["flows_l_min"][i - 1])
            duration = Decimal(time) - Decimal(times[i - 1])
            exposure += flow * duration / volume
        fraction = (-exposure).exp()
        rows.append(
            {
                "time_min": time,
                "number_cm3": float(Decimal(case["number_cm3"]) * fraction),
                "tracer_ug_m3": float(Decimal(case["tracer_ug_m3"]) * fraction),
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
            if row["time_min"] != target["time_min"]:
                errors.append(f"row {i} time_min must equal {target['time_min']}")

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
