"""Private, reproducible process-discovery experiments."""

import random
import sys
from pathlib import Path

from aeroagentbench.evaluation import ROOT, digest, environment, write_json

from .physics import LEVELS, packet

HERE = Path(__file__).parent
TARGETS = {"astra": "gpt-6.3-astra", "nemotron": "opencode/nemotron-3.5-lightning-free"}
MODELS = {
    "astra": "Astra",
    "nemotron": "Nemotron 3.5 Lightning",
}


def version():
    return {
        "environment": environment(),
        "files": {
            p.name: digest(p)
            for p in sorted(HERE.iterdir())
            if p.name in ("task.md", "physics.py")
        },
    }


def protocol():
    return {
        name: digest(HERE / name) for name in ("__init__.py", "score.py", "panel.py")
    }


def assignments(phase, seed):
    rng = random.Random(seed)
    for block in range(1, 3 if phase == "calibration" else 5):
        keys = [rng.getrandbits(64) for _ in range(2)]
        for model in ["astra"] if phase == "calibration" else MODELS:
            yield (
                f"{model}-{block}",
                {
                    "model": MODELS[model],
                    "target": TARGETS[model],
                    "block": block,
                    "keys": keys,
                },
            )


def prepare(root, phase, level, seed):
    root = root.resolve()
    if root.is_relative_to(ROOT.resolve()):
        raise ValueError("Use a private directory outside the checkout")
    if level not in LEVELS or phase not in ("calibration", "evaluation"):
        raise ValueError("Invalid level or phase")
    root.mkdir(mode=0o700, parents=True)
    runs = {}
    for name, run in assignments(phase, seed):
        data, _ = packet(run["keys"][0], level)
        path = root / name
        path.mkdir()
        write_json(path / "case.json", data)
        (path / "TASK.md").write_text(
            (HERE / "task.md").read_text().format(directory=path, python=sys.executable)
        )
        runs[name] = {
            **run,
            "prompt": digest(path / "TASK.md"),
            "case": digest(path / "case.json"),
        }
    write_json(
        root / "plan.json",
        {
            "phase": phase,
            "level": level,
            "seed": seed,
            "runs": runs,
            "version": version(),
            "protocol": protocol(),
        },
    )
