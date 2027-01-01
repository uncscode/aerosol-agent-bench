"""Summarize all completed Astra calibration rounds in chronological order."""

import argparse
import json
from pathlib import Path
from statistics import mean

from aeroagentbench.evaluation import digest, read_json

from .catalog import packet
from .discovery import NOISE
from .power import power
from .session import grade_path, summary

LOW, HIGH = 4.5, 5.5
START = min(NOISE, key=lambda sigma: abs(power(sigma) - 0.5))


def decision(sigma, score, tried):
    """Only noise changes between rounds. Never reroll at the same level."""
    if LOW <= score <= HIGH:
        return "freeze", sigma
    index = NOISE.index(sigma) + (1 if score > HIGH else -1)
    if not 0 <= index < len(NOISE):
        return "limit", None
    if NOISE[index] in tried:
        return "bracket", None
    return "continue", NOISE[index]


def replayed(root, name, run):
    """A submitted answer may have partial credit even when replay was skipped."""
    path = grade_path(root, name)
    grade = read_json(path)
    if (
        grade["errors"]
        or grade["status"] != "scored"
        or not any(case["reproducibility"] for case in grade["cases"].values())
    ):
        return False
    for index in (0, 1):
        folder = path.parent / str(index)
        try:
            results = read_json(folder / "results.json")
            events = read_json(folder / "events.json")
            if (
                not isinstance(results, dict)
                or not results.keys() & run["problems"].keys()
                or not isinstance(events, dict)
                or not isinstance(events.get("calls"), dict)
                or digest(folder / "solution.py") != grade["files"]["solution.py"]
                or read_json(folder / "case.json") != packet(run, index)[0]
            ):
                return False
        except (OSError, ValueError, RecursionError):
            return False
    return True


def evaluate(roots):
    sigma = START
    action = "continue"
    tried, seeds, threads = set(), set(), set()
    history = []
    images = None
    for root in roots:
        cfg = read_json(root / "plan.json")
        options = cfg["options"].copy()
        options.pop("docker", None)
        if history and cfg.get("images") != images:
            raise ValueError("Changed calibration environment")
        images = cfg.get("images")
        if action != "continue" or options != {
            "calibration": True,
            "sigma": sigma,
            "astra_only": True,
            "multistep": True,
        }:
            raise ValueError("Unexpected phase, noise or extra round")
        if cfg["seed"] in seeds:
            raise ValueError("Repeated study seed")
        seeds.add(cfg["seed"])
        rows = summary(root)
        for name in [*cfg["runs"], "panel-1-a", "panel-1-b", "panel-2-a", "panel-2-b"]:
            thread = read_json(root / f"{name}.json")["thread"]
            if thread in threads:
                raise ValueError("Repeated T3 thread across rounds")
            threads.add(thread)
        sessions = [
            mean(r["score"] for r in rows if r["block"] == block) for block in "12"
        ]
        score = mean(r["score"] for r in rows)
        measured = [r for r in rows if r["status"] == "scored"]
        history.append(
            {
                "sigma": sigma,
                "tracer_power": power(sigma),
                "session_means": sessions,
                "mean": score,
                "measured": len(measured),
                "stages": {
                    k: mean(r["stages"][k] for r in measured) if measured else None
                    for k in ("deterministic", "pair", "forecast")
                },
                "reproduced": sum(r["replay"] for r in rows),
                "reviews": sum(len(r["reviews"]) for r in rows),
            }
        )
        tried.add(sigma)
        action, sigma = decision(sigma, score, tried)
        if len(measured) != len(rows) or not all(
            replayed(root, name, run) for name, run in cfg["runs"].items()
        ):
            action, sigma = "inspect incomplete sessions", None
    return {"rounds": history, "action": action, "sigma": sigma}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="*", type=Path)
    print(json.dumps(evaluate(parser.parse_args().roots), allow_nan=False, indent=2))
