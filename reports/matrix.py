"""Standalone, private 50-problem report. Never export participant text."""

import argparse
import json
import math
from pathlib import Path

from aeroagentbench.evaluation import ROOT, read_json, write_json
from comparison.pilot import ARMS
from problems.catalog import IDS, module
from problems.methods import LABELS
from problems.session import summary
from studies import MODELS


def _variant(record):
    """Identify the rubric before discarding diagnostics for unmeasured rows."""
    stages = record.get("stages", {})
    sigma = record.get("sigma")
    if sigma is not None:
        if type(sigma) not in (float, int) or not 0 < sigma < math.inf:
            raise ValueError("Invalid log noise standard deviation")
        fields = {"deterministic", "pair", "forecast"}
    else:
        fields = {"baseline", "followup"} if stages else set()
    if (
        not isinstance(stages, dict)
        or stages.keys() != fields
        or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in stages.values())
    ):
        raise ValueError("Invalid stage diagnostics for this study")
    return bool(stages), sigma


def render(
    records,
    *,
    unavailable=None,
    astra_only=False,
    recovery=None,
    chat_model=None,
    docker=False,
):
    """Require complete scores unless an explicit provider outage is supplied.

    A provisional view keeps all planned sessions visible. The final CLI
    always requires full evidence and never accepts a missing result.
    """
    unavailable = {} if unavailable is None else unavailable
    records = list(records)
    for (model, arm, block), reason in unavailable.items():
        if (
            reason not in ("quota exhausted", "not launched")
            or block not in "12345"
            or len(block) != 1
        ):
            raise ValueError("Invalid outage")
        for key in IDS[(int(block) - 1) * 10 : int(block) * 10]:
            records.append(
                {
                    "model": model,
                    "arm": arm,
                    "block": block,
                    "id": key,
                    "status": reason,
                    "score": None,
                    "science": None,
                    "speed": None,
                    "replay": None,
                    "method": None,
                    "reviews": [],
                    "elapsed_s": None,
                    "executed_model": None,
                }
            )
    models = {"astra": MODELS["astra"]} if astra_only else MODELS
    if chat_model is not None:
        if not docker or astra_only:
            raise ValueError("Expected a dedicated Docker chat plan")
        models = {"chat": chat_model}
    expected = {(model, arm, key) for model in models for arm in ARMS for key in IDS}
    if (
        len(records) != len(expected)
        or {(r["model"], r["arm"], r["id"]) for r in records} != expected
    ):
        raise ValueError("Expected exactly one result per model, condition and problem")
    variants = {_variant(r) for r in records if r["score"] is not None}
    if len(variants) > 1:
        raise ValueError("Cannot combine study variants or noise levels")
    multistep, sigma = next(iter(variants), (False, None))
    if recovery is not None and (sigma is None or unavailable):
        raise ValueError("Recovery audit requires a complete discovery study")
    rows = []
    for r in records:
        if r["block"] != str((int(r["id"]) - 1) // 10 + 1):
            raise ValueError("Mismatched block")
        if (r["model"], r["arm"], r["block"]) not in unavailable and (
            r["method"] not in LABELS
            or type(r["score"]) not in (float, int)
            or not 0 <= r["score"] <= 10
        ):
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
        rows[-1]["stages"] = r.get("stages", {}) if r["status"] == "scored" else {}
        if r["arm"] == "open":
            rows[-1].update(packages=r.get("packages", []), calls=r.get("calls", []))
    data = {
        "models": models,
        "docker": docker,
        "multistep": multistep,
        "sigma": sigma,
        "recovery": recovery,
        "conditions": ARMS,
        "methods": LABELS,
        "rows": rows,
        "titles": {key: module(key)[0].TITLES[module(key)[1]] for key in IDS},
        "unknown": len(
            {
                (r["arm"], r["model"], r["block"])
                for r in records
                if r["score"] is not None and not r["executed_model"]
            }
        ),
    }
    raw = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    return (
        Path(__file__)
        .with_suffix(".html")
        .read_text()
        .replace(
            "__OPEN_CHOICE__", Path(__file__).with_name("open_choice.html").read_text()
        )
        .replace("__PAYLOAD__", raw)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if root.is_relative_to(ROOT.resolve()):
        parser.error("Use a private root")
    records = summary(root)
    options = read_json(root / "plan.json")["options"]
    if options.get("calibration"):
        parser.error("Use problems.calibrate for calibration rounds")
    recovery = None
    if options.get("sigma") is not None:
        from .recoverability import audit

        recovery = audit(root, records=records)
    page = render(
        records,
        astra_only=options["astra_only"],
        recovery=recovery,
        docker=options.get("docker", False),
        chat_model=options.get("chat", {}).get("model"),
    )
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
