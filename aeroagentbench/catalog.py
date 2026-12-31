"""Map public case IDs to trusted task templates, judges and replay inputs."""

import shlex
import shutil
import sys
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = "dilution-01"
JUDGES = {"dilution": "science", "lognormal": "lognormal", "inference": "inference"}


@dataclass(frozen=True)
class Task:
    family: str
    case: Path

    @property
    def directory(self):
        return self.case.parent.parent

    @property
    def id(self):
        return f"{self.family}-{self.case.stem}"

    @property
    def judge(self):
        return import_module(f".{JUDGES[self.family]}", __package__)

    def prepare(self, workspace):
        workspace = workspace.resolve()
        workspace.mkdir(mode=0o700, parents=True)
        shutil.copyfile(self.case, workspace / "case.json")
        wrapper = Path.home() / ".local/bin/dev-run"
        prefix = [str(wrapper), "light", "--"] if wrapper.is_file() else []
        prompt = (self.directory / "prompt.md").read_text(encoding="utf-8")
        rendered = prompt.format(
            workspace=workspace,
            python=shlex.quote(sys.executable),
            command=shlex.join([*prefix, sys.executable, "solution.py"]),
        )
        path = workspace / "TASK.md"
        path.write_text(rendered, encoding="utf-8")
        return path


def catalog():
    tasks = {}
    for family in JUDGES:
        for path in sorted((ROOT / "tasks" / family / "cases").glob("*.json")):
            task = Task(family, path)
            tasks[task.id] = task
    return tasks


def resolve(case_id):
    try:
        return catalog()[case_id]
    except KeyError:
        raise ValueError(f"Unknown case {case_id!r}") from None
