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
    if not isinstance(audit, list) or len(audit) != 2:
        raise ValueError("Expected a method and audit reason for each submitted answer")
    method, reason = audit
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
