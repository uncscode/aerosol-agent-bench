"""Standalone, private 50-problem report. Never export participant text."""

import argparse
import json
from pathlib import Path

from aeroagentbench.evaluation import ROOT, read_json, write_json
from comparison.pilot import ARMS
from problems.catalog import IDS, module
from problems.methods import LABELS
from problems.session import summary
from studies import MODELS


def render(records):
    expected = {(model, arm, key) for model in MODELS for arm in ARMS for key in IDS}
    if (
        len(records) != len(expected)
        or {(r["model"], r["arm"], r["id"]) for r in records} != expected
    ):
        raise ValueError("Expected exactly one result per model, condition and problem")
    rows = []
    for r in records:
        if r["method"] not in LABELS or not 0 <= r["score"] <= 10:
            raise ValueError("Invalid entry")
        rows.append(
            {
                k: r[k]
                for k in (
                    "model",
                    "arm",
                    "id",
                    "block",
                    "status",
                    "score",
                    "method",
                    "science",
                    "reviews",
                    "replay",
                    "speed",
                    "elapsed_s",
                )
            }
        )
    data = {
        "models": MODELS,
        "conditions": ARMS,
        "methods": LABELS,
        "rows": rows,
        "titles": {key: module(key)[0].TITLES[module(key)[1]] for key in IDS},
        "unknown": len(
            {
                (r["arm"], r["model"], r["block"])
                for r in records
                if not r["executed_model"]
            }
        ),
    }
    raw = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    return Path(__file__).with_suffix(".html").read_text().replace("__PAYLOAD__", raw)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if root.is_relative_to(ROOT.resolve()):
        parser.error("Use a private root")
    records = summary(root)
    page = render(records)
    target = root / "summary.json"
    if target.exists():
        if read_json(target) != records:
            parser.error("The previous summary differs from the current evidence")
    else:
        write_json(target, records)
    with (root / "dashboard.html").open("x") as f:
        f.write(page)


if __name__ == "__main__":
    main()
