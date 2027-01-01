"""Implementation method is audited independently of score and package assignment."""

from statistics import mean

LABELS = {
    "direct": "Direct package calculation",
    "extension": "Package extension",
    "hand": "Handwritten physics",
    "unverified": "Unverified or missing",
}


def classify(row, audit):
    """An import, a claim, or a decorative call is insufficient evidence."""
    if not row["review"]:
        return "unverified"
    if not isinstance(audit, list) or len(audit) not in (2, 3):
        raise ValueError("Expected a method and audit reason for each submitted answer")
    method, reason = audit[:2]
    if method not in LABELS or not isinstance(reason, str) or not reason.strip():
        raise ValueError("Invalid method audit")
    if method in ("extension", "direct") and not row["calls"]:
        raise ValueError("Require native returns in original and fresh replay")
    return method


def categories(results):
    output = {}
    for key in LABELS:
        subset = [r for r in results if r["method"] == key]
        output[key] = {
            "n": len(subset),
            "score": mean(r["score"] for r in subset) if subset else None,
        }
    return output


def attribution(row, audit, arm):
    """Credit only audited packages with observed returns on both packets."""
    from comparison.pilot import PACKAGES

    method = classify(row, audit)
    calls = row["calls"]
    observed = {fn.partition(".")[0].lower() for fn in calls}
    names = audit[2] if audit and len(audit) == 3 else []
    if not isinstance(names, list) or not all(isinstance(p, str) for p in names):
        raise ValueError("Expected package keys")
    if method in ("direct", "extension"):
        if arm != "open" and len(audit) == 2:
            names = [arm]
        if (
            not names
            or len(set(names)) != len(names)
            or not set(names) <= (PACKAGES.keys() & observed)
            or (arm != "open" and names != [arm])
        ):
            raise ValueError(
                "Identify contributing packages with matching replay evidence"
            )
    elif names:
        raise ValueError("No package attribution for handwritten or unverified answers")
    return {
        "method": method,
        "packages": sorted(names),
        "calls": calls if arm == "open" else [],
    }
