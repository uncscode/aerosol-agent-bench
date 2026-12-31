"""Replay and partial credit for the timed native chamber task."""

import math

from .observe import matches
from .physics import EDDY, FLOWS, predict


def agrees(a, b):
    """Compare reported fields with relative tolerance, including tiny counts."""
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(agrees(x, y) for x, y in zip(a, b))
    if type(a) not in (int, float) or type(b) not in (int, float):
        return False
    try:
        return (
            math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-7)
        )
    except OverflowError:
        return False


def reproduced(submitted, replayed):
    return (
        complete(submitted)
        and complete(replayed)
        and all(
            agrees(submitted[key], replayed[key])
            for key in (
                "eddy_s",
                "flow_l_min",
                "sample",
                "forecast",
                "switch",
                "wall_s",
            )
        )
    )


def efficiency(seconds):
    if type(seconds) not in (int, float) or not 0 <= seconds <= 600:
        return 0
    if seconds < 180:
        return 1
    if seconds < 300:
        return 0.75
    return 0.5 if seconds < 480 else 0.25


def first_native(folder, start, elapsed):
    log = folder / "first.jsonl"
    if not log.is_file() or start is None or elapsed is None:
        return None
    times = []
    for line in log.read_text().splitlines():
        try:
            dt = float(line) - start
        except ValueError:
            continue
        if 0 <= dt <= elapsed:
            times.append(dt)
    return min(times, default=None)


def pair(row, key):
    v = row.get(key)
    return (
        isinstance(v, list)
        and len(v) == 2
        and all(type(x) in (float, int) and 0 < x < 1e100 for x in v)
    )


def complete(row):
    return (
        isinstance(row, dict)
        and row.get("flow_l_min") in FLOWS
        and row.get("eddy_s") in EDDY
        and all(pair(row, k) for k in ("wall_s", "sample", "forecast", "switch"))
    )


def package(study, row, records, deny):
    if not complete(row):
        return 0, False
    f, e = row["flow_l_min"], row["eddy_s"]
    expected = predict(study, f, e)
    wall = "wall" not in deny and agrees(row["wall_s"], expected["wall_s"])
    dilution = "dilution" not in deny
    for i, (d, v) in enumerate(study["transport"]):
        wall &= matches(
            records, "wall", [e, d, v, study["radius_m"]], expected["wall_s"][i]
        )
        for factor, n, dt in (
            (1, study["initial_cm3"][i], study["sample_s"]),
            (1, expected["sample"][i], study["future_s"]),
            (study["flow_factor"], expected["sample"][i], study["future_s"]),
        ):
            rate = expected["exchange_s"] * factor
            dilution &= matches(
                records, "dilution", [rate, n, dt], n * math.exp(-rate * dt)
            )
    consistent = all(
        agrees(row[k], expected[k]) for k in ("sample", "forecast", "switch")
    )
    return int(wall) + int(dilution and consistent), consistent and agrees(
        row["wall_s"], expected["wall_s"]
    )


def component(study, truth, row, records, deny):
    if not isinstance(row, dict):
        row = {}
    science = 0
    valid = True
    for key in ("forecast", "switch"):
        if not pair(row, key):
            valid = False
            continue
        for x, y in zip(row[key], truth[key], strict=True):
            science += math.exp(-abs(math.log(x) - math.log(y)) / 0.1)
            valid &= abs(x / y - 1) <= 0.1
    identity = sum(0.5 for k in ("flow_l_min", "eddy_s") if row.get(k) == truth[k])
    points, consistent = package(study, row, records, deny)
    return {
        "science": science,
        "identity": identity,
        "native": points,
        "valid": valid and consistent,
    }


def combine(a, b, review_a, review_b, repro, seconds, status):
    result = {
        "science": (a["science"] + b["science"]) / 2,
        "discovery": (a["identity"] + b["identity"] + review_a + review_b) / 2,
        "native": (a["native"] + b["native"]) / 2 if repro else 0,
        "reproducibility": int(repro),
        "efficiency": efficiency(seconds) if repro and a["valid"] and b["valid"] else 0,
    }
    if status != "scored":
        result = {k: 0 for k in result}
    return {
        **result,
        "score": sum(result.values()),
        "review_a": review_a,
        "review_b": review_b,
    }
