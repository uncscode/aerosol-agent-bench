"""Frozen ten-point rubric for an original packet and one unseen intervention."""

from math import isclose
from statistics import mean

from native.score import agrees
from problems.session import numeric_answers

KEYS = tuple(f"{i:02}" for i in range(1, 11))
WEIGHTS = {"anchor": 1.5, "inference": 2.5, "forecast": 3.5}
CRITERIA = {
    "balance": "Derive the anchor from the given physics. Show a numerical substitution with units and a physical interpretation.",
    "rival": "Name a plausible competing model or shortcut. Compute its prediction and quantify the difference on an observation or diagnostic that distinguishes it.",
    "sensitivity": "Perturb a named physical input by a stated amount and quantify the effect on one forecast. Explain the direction or an ambiguity.",
    "check": "Verify an output with an independent balance, limiting case or second numerical method. State the expected value, observed residual and an appropriate tolerance.",
}
GATES = {"balance": "anchor", "rival": "inference", "sensitivity": "forecast"}


def validate(bank):
    """Reject missing variants, changed contracts, and accidental answer columns."""
    if not isinstance(bank, dict) or set(bank) != set(KEYS):
        raise ValueError("Expected exactly puzzles 01 through 10")
    for key, variants in bank.items():
        if not isinstance(variants, list) or len(variants) != 2:
            raise ValueError(f"{key} requires two realizations")
        for row, truth in variants:
            if (
                not isinstance(row, dict)
                or set(row) != {"title", "question", "inputs", "groups"}
                or not all(
                    isinstance(row[s], str) and row[s].strip()
                    for s in ("title", "question")
                )
                or not isinstance(row["inputs"], dict)
                or not row["inputs"]
            ):
                raise ValueError(f"{key} has invalid task data")
            groups = row["groups"]
            if (
                not isinstance(groups, dict)
                or groups.keys() != WEIGHTS.keys()
                or not all(
                    isinstance(g, list)
                    and g
                    and all(isinstance(n, str) and n.isidentifier() for n in g)
                    for g in groups.values()
                )
            ):
                raise ValueError(f"{key} has invalid scoring groups")
            fields = [n for g in groups.values() for n in g]
            if (
                len(fields) != len(set(fields))
                or not isinstance(truth, dict)
                or set(fields) != truth.keys()
                or numeric_answers(truth, fields) != truth
            ):
                raise ValueError(f"{key} has invalid reference fields")
        (one, a), (two, b) = variants
        if (
            any(one[k] != two[k] for k in ("question", "title", "groups"))
            or one["inputs"] == two["inputs"]
            or a == b
        ):
            raise ValueError(
                f"{key} requires changed inputs and targets with the same contract"
            )


def correct(value, expected):
    return value is not None and isclose(value, expected, rel_tol=1e-4, abs_tol=1e-30)


def measure(variants, submitted, original, fresh):
    """Both runs must demonstrate the same field to earn fresh-input credit."""
    (task, ref), (_, other) = variants
    a, b, c = (numeric_answers(row, ref) for row in (submitted, original, fresh))
    repeat = {k for k in a if k in b and agrees(a[k], b[k])}
    hits = {k for k in repeat if correct(a[k], ref[k]) and correct(b[k], ref[k])}
    fresh_hits = {k for k in repeat if correct(c.get(k), other[k])}
    stages = {}
    for group, fields in task["groups"].items():
        stages[group] = [
            len(keys.intersection(fields)) / len(fields) for keys in (hits, fresh_hits)
        ]
    eligible = {label: stages[group][0] == 1 for label, group in GATES.items()}
    eligible["check"] = bool(hits)
    return {
        "stages": stages,
        "science": sum(
            WEIGHTS[label] * mean(fractions) for label, fractions in stages.items()
        ),
        "reproduced": repeat == ref.keys() and c.keys() == ref.keys(),
        "eligible": eligible,
    }


def rating(raw):
    if not isinstance(raw, dict) or raw.keys() != CRITERIA.keys():
        raise ValueError("Rate all four criteria")
    votes = {}
    for label, item in raw.items():
        if (
            not isinstance(item, list)
            or len(item) != 2
            or type(item[0]) is not int
            or item[0] not in (0, 1)
            or not isinstance(item[1], str)
            or not item[1].strip()
        ):
            raise ValueError("Expected binary vote and justification")
        votes[label] = item[0]
    return votes


def total(row, judges):
    if judges and len(judges) != 2:
        raise ValueError("Two independent reviews required")
    evidence = {
        label: 0.5 * mean(j[label] for j in judges) if allowed and judges else 0
        for label, allowed in row["eligible"].items()
    }
    replay = 0.5 if row["reproduced"] and row["science"] > 0 else 0
    return {
        **row,
        "evidence": evidence,
        "replay": replay,
        "votes": judges,
        "score": row["science"] + sum(evidence.values()) + replay,
    }
