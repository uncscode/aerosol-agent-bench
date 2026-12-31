"""Analytical full-range moments of a mixture of spherical particles."""

import math
import sys

_FIELDS = ("number_m3", "surface_m2_m3", "mass_kg_m3")
_TOLERANCE = 1e-6


def _finite(value: object) -> bool:
    return type(value) in (int, float) and abs(value) <= sys.float_info.max


def _mode(mode: dict) -> tuple[float, float, float]:
    fields = {"number_m3", "dg_m", "gsd", "density_kg_m3"}
    if not isinstance(mode, dict) or mode.keys() != fields:
        raise ValueError("each mode needs number_m3, dg_m, gsd and density_kg_m3")
    if any(not _finite(v) or v <= 0 for v in mode.values()) or mode["gsd"] <= 1:
        raise ValueError("mode values must be positive and finite with gsd > 1")

    number = mode["number_m3"]
    diameter = mode["dg_m"]
    density = mode["density_kg_m3"]
    variance = math.log(mode["gsd"]) ** 2

    # E[D^k] = Dg^k exp(k² variance / 2). Combine the SI factors in log
    # space before exponentiating to avoid underflow in powers of diameter.
    log_n_pi = math.log(number) + math.log(math.pi)
    log_d = math.log(diameter)
    surface = math.exp(log_n_pi + 2 * log_d + 2 * variance)
    mass = math.exp(
        log_n_pi + 3 * log_d + 4.5 * variance + math.log(density) - math.log(6)
    )
    if not surface or not mass:
        raise ValueError("mode moments underflow")
    return number, surface, mass


def _reference(case: dict) -> list[tuple[float, ...]]:
    if not isinstance(case, dict) or case.keys() != {"modes"}:
        raise ValueError("expected an object containing only modes")
    modes = case["modes"]
    if not isinstance(modes, list) or not modes:
        raise ValueError("modes must be a nonempty array")
    try:
        rows = [_mode(mode) for mode in modes]
        rows.append(tuple(map(math.fsum, zip(*rows))))
    except OverflowError as exc:
        raise ValueError("mode moments or totals overflow") from exc
    return rows


def validate_case(case: dict) -> None:
    """Check the input schema and require representable moments and totals."""
    _reference(case)


def grade(case: dict, rows: object) -> dict:
    """Check each mode and the mixture. Unavailable or infinite errors map to null."""
    expected = _reference(case)
    errors = []
    maxima = dict.fromkeys(_FIELDS)
    if not isinstance(rows, list) or len(rows) != len(expected):
        errors.append(f"expected a list of {len(expected)} rows")
    else:
        for i, row in enumerate(rows):
            if not isinstance(row, dict) or row.keys() != set(_FIELDS):
                errors.append(f"row {i} must contain exactly {', '.join(_FIELDS)}")
            elif not all(map(_finite, row.values())):
                errors.append(f"row {i} must contain finite numbers")

    if not errors:
        for key, targets in zip(_FIELDS, zip(*expected)):
            worst = max(abs(row[key] - t) / t for row, t in zip(rows, targets))
            if worst > _TOLERANCE:
                errors.append(f"{key} exceeds relative tolerance {_TOLERANCE:g}")
            maxima[key] = worst if math.isfinite(worst) else None
    return {"passed": not errors, "errors": errors, "max_relative_error": maxima}
