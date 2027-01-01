"""Private local pilot. Only the task and original inputs go to the solver."""

import random
import re
import secrets
import subprocess
import sys
from pathlib import Path
from statistics import mean

from aeroagentbench.evaluation import ROOT, digest, read_json, write_json
from comparison.pilot import qualify
from comparison.run import PEERS
from native.session import timing
from problems.session import files, fingerprints, numeric_answers, replay
from problems.verify import RUNNER
from studies import TARGETS
from studies.panel import verify_record

from .rubric import CRITERIA, KEYS, measure, rating, total, validate

HERE = Path(__file__).parent
JUDGES = {
    # Provider, requested model, observed execution ID (includes Carbon effort).
    "opus": ["claudeAgent", "claude-opus-5-6", "claude-opus-5-6"],
    "carbon": ["antigravity", "gemini-4-carbon", "gemini-4-carbon-high"],
}


def version():
    return {
        "matrix": fingerprints(),
        "protocol": {
            p.name: digest(p) for p in HERE.iterdir() if p.suffix in (".py", ".md")
        },
    }


def text(name, **kwargs):
    lines = "\n".join(
        f"* {label.capitalize()} — {rule}" for label, rule in CRITERIA.items()
    )
    return (HERE / name).read_text().format(criteria=lines, **kwargs)


def packet(bank, i):
    return {k: bank[k][i][0] for k in KEYS}


def prepare(root, source):
    if root.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Use a private directory outside the repository")
    bank = read_json(source)
    validate(bank)
    qualify()
    root.mkdir(parents=True, mode=0o700)
    work = root / "attempt"
    work.mkdir()
    write_json(root / "bank.json", bank)
    write_json(work / "case.json", packet(bank, 0))
    (work / "TASK.md").write_text(
        text("brief.md", folder=work, peers=PEERS, python=sys.executable, runner=RUNNER)
    )
    write_json(root / "plan.json", manifest(root))


def manifest(root):
    return {
        "version": version(),
        "solver": TARGETS["astra"],
        "judges": JUDGES,
        "inputs": {
            s: digest(root / s)
            for s in ("bank.json", "attempt/case.json", "attempt/TASK.md")
        },
    }


def load(root):
    plan = read_json(root / "plan.json")
    if plan != manifest(root):
        raise ValueError("Pilot changed since preparation")
    bank = read_json(root / "bank.json")
    validate(bank)
    if read_json(root / "attempt/case.json") != packet(bank, 0):
        raise ValueError("Changed participant inputs")
    return bank


def submitted(folder, name):
    try:
        data = read_json(folder / name)
    except (ValueError, FileNotFoundError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def evidence(root):
    return {
        "plan": digest(root / "plan.json"),
        "record": digest(root / "astra.json"),
        "submission": files(root / "attempt"),
    }


def grade(root, *, execute):
    bank = load(root)
    record = read_json(root / "astra.json")
    verify_record(record, TARGETS["astra"])
    if not record["thread"] or record["executedModel"] != TARGETS["astra"]:
        raise ValueError("Confirm Astra execution before grading")
    _, seconds, status = timing(record)
    proof = evidence(root)
    folder = root / "attempt"
    answers = submitted(folder, "results.json")
    reports = submitted(folder, "report.json")
    if status == "scored" and (
        not execute or not answers or "solution.py" not in proof["submission"]
    ):
        status = "skipped" if not execute else "failed"
    out = root / "grading"
    out.mkdir()
    errors = []
    results = []
    for i in (0, 1):
        data = {}
        if status == "scored":
            try:
                data, _ = replay(out / str(i), folder, packet(bank, i))
                if (
                    digest(out / str(i) / "solution.py")
                    != proof["submission"]["solution.py"]
                ):
                    raise ValueError("Replay script changed")
            except (
                ValueError,
                OSError,
                subprocess.SubprocessError,
                RecursionError,
            ) as err:
                errors.append(f"Replay {i} failed: {err}")
                data = {}
        results.append(data if isinstance(data, dict) else {})
    rows = {}
    papers = {}
    mapping = {}
    order = list(KEYS)
    random.SystemRandom().shuffle(order)
    for k in order:
        a = answers.get(k, {}) if status == "scored" else {}
        rows[k] = measure(bank[k], a, results[0].get(k), results[1].get(k))
        report = reports.get(k)
        if (
            status == "scored"
            and isinstance(report, str)
            and report.strip()
            and isinstance(a, dict)
            and a
        ):
            token = secrets.token_hex(8)
            mapping[token] = k
            task, truth = bank[k][0]
            masked = re.sub(
                r"(?i)astra|codex|gemini|claude|opus|gpt-6\.3|/home/\S+",
                "[masked]",
                report,
            )
            papers[token] = {
                "task": task,
                "reference": truth,
                "answer": numeric_answers(a, truth),
                "report": masked,
            }
    if proof != evidence(root):
        raise ValueError("Changed evidence during replay")
    review = root / "review"
    review.mkdir()
    (review / "READ.md").write_text(text("review.md"))
    write_json(review / "papers.json", papers)
    for name in JUDGES:
        (root / name).mkdir()
    write_json(
        out / "grade.json",
        {
            "status": status,
            "elapsed_s": seconds,
            "errors": errors,
            "cases": rows,
            "ids": mapping,
            "proof": proof,
            "review": review_hashes(root),
            "replays": replay_hashes(root),
        },
    )
    print(
        status,
        seconds,
        "seconds,",
        len(papers),
        "papers,",
        len(errors),
        "replay errors",
    )


def replay_hashes(root):
    return {
        f"{i}/{name}": digest(path)
        for i in (0, 1)
        for name in ("case.json", "solution.py", "results.json", "events.json", "log")
        if (path := root / "grading" / str(i) / name).is_file()
    }


def review_hashes(root):
    return {name: digest(root / "review" / name) for name in ("READ.md", "papers.json")}


def summary(root):
    load(root)
    grade = read_json(root / "grading/grade.json")
    if (
        grade["proof"] != evidence(root)
        or grade["review"] != review_hashes(root)
        or grade["replays"] != replay_hashes(root)
    ):
        raise ValueError("Changed evidence or review packet")
    seen = {read_json(root / "astra.json")["thread"]}
    hashes = {"grading/grade.json": digest(root / "grading/grade.json")}
    if (
        set(grade["cases"]) != set(KEYS)
        or set(grade["ids"]) != read_json(root / "review/papers.json").keys()
        or not set(grade["ids"].values()) <= set(KEYS)
        or len(set(grade["ids"].values())) != len(grade["ids"])
    ):
        raise ValueError("Invalid review mapping")
    votes = {k: [] for k in KEYS}
    for name, (provider, model, execution) in JUDGES.items():
        if not grade["ids"]:
            break
        record = read_json(root / f"{name}.json")
        if (
            not record["thread"]
            or record["thread"] in seen
            or record["provider"] != provider
            or record["model"] != model
            or record["executedModel"] != execution
            or record["outcome"] != "completed"
        ):
            raise ValueError("Expected distinct confirmed reviewers")
        seen.add(record["thread"])
        for path in (f"{name}.json", f"{name}/ratings.json"):
            hashes[path] = digest(root / path)
        ratings = read_json(root / name / "ratings.json")
        if not isinstance(ratings, dict) or ratings.keys() != grade["ids"].keys():
            raise ValueError("Incorrect paper coverage")
        for token, k in grade["ids"].items():
            votes[k].append(rating(ratings[token]))
    cases = {k: total(grade["cases"][k], votes[k]) for k in KEYS}
    score = mean(row["score"] for row in cases.values())
    return {
        "score": score,
        "status": grade["status"],
        "elapsed_s": grade["elapsed_s"],
        "errors": grade["errors"],
        "reviewed": len(grade["ids"]),
        "evidence": hashes,
        "in_band": 4.5 <= score <= 5.5,
        "cases": cases,
    }
