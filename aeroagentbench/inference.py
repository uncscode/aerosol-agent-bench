"""Judge exact endpoint observations under three multiplicative losses."""

from itertools import pairwise, product

_FIELDS = ("tracer_per_mille", "mass_per_mille", "number_per_mille")
_PROCESSES = ("dilution", "wall_loss", "coagulation")


def validate_case(case: dict) -> None:
    """Require exact, physically ordered retentions and a number decrease."""
    if not isinstance(case, dict) or "number_per_mille" not in case:
        raise ValueError("expected an object containing number_per_mille")
    if case.keys() - set(_FIELDS):
        raise ValueError("unknown observation")
    upper = 1000
    for key in _FIELDS:
        if key in case:
            value = case[key]
            if type(value) is not int or not 1 <= value <= upper:
                raise ValueError(f"{key} must be an integer from 1 to {upper}")
            upper = value
    if case["number_per_mille"] == 1000:
        raise ValueError("particle number must decrease")


def _compatible(case: dict) -> set[str]:
    # The four cumulative retentions are 1, D, D*W, D*W*C.
    observed = [(0, 1000)] + [
        (i, case[key]) for i, key in enumerate(_FIELDS, 1) if key in case
    ]
    names = set()
    for active in product((False, True), repeat=3):
        # Any positive drop can be split among any nonempty set of factors
        # between successive observations. Equality forces all of them off.
        if all(
            any(active[i:j]) == (left > right)
            for (i, left), (j, right) in pairwise(observed)
        ):
            names.add("+".join(p for p, on in zip(_PROCESSES, active) if on))
    return names


def grade(case: dict, rows: object) -> dict:
    """Check the full compatible set and the strength of each conclusion."""
    validate_case(case)
    names = _compatible(case)
    coag = {name for name in names if name.endswith("coagulation")}
    status = "supported" if len(names) == 1 else "underdetermined"
    verdict = "excluded" if not coag else "required" if coag == names else "possible"
    fields = {"compatible", "status", "coagulation", "kernel_identifiable"}
    errors = []
    if not isinstance(rows, dict) or rows.keys() != fields:
        errors.append("expected an object with exactly " + ", ".join(sorted(fields)))
    else:
        submitted = rows["compatible"]
        if (
            not isinstance(submitted, list)
            or len(submitted) != len(names)
            or not all(isinstance(item, str) for item in submitted)
            or set(submitted) != names
        ):
            errors.append("compatible must list every compatible subset exactly once")
        if rows["status"] != status:
            errors.append("incorrect status for the compatible subsets")
        if rows["coagulation"] != verdict:
            errors.append("incorrect conclusion about coagulation")
        if rows["kernel_identifiable"] is not False:
            errors.append("incorrect kernel_identifiable value or type")
    return {"passed": not errors, "errors": errors, "max_relative_error": {}}
