"""Run one private, timed attempt with a text-only participant or import a T3 script."""

import hashlib
import os
import re
import secrets
import signal
from datetime import UTC, datetime

from aeroagentbench.evaluation import read_json, write_json
from problems.catalog import packet

from .driver import Chat, drive
from .runtime import MAX_FILE, Workspace, save, submit


def route(model):
    endpoint = os.environ["AAB_CHAT_ENDPOINT"]
    Chat(endpoint, model)  # Validate before freezing the plan, without a request.
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:+-]{0,199}", model):
        raise ValueError("Expected a versioned model ID")
    return {
        "model": model,
        "endpoint_sha256": hashlib.sha256(endpoint.encode()).hexdigest(),
    }


def verify_chat(record, run, folder):
    from native.session import timing

    config = run["chat"]
    if (
        record["thread"] != (folder / "started").read_text()
        or record["provider"] != "docker-chat"
        or record["image"] != run["image"]
        or record["model"] != config["model"]
        or record["endpoint_sha256"] != config["endpoint_sha256"]
        or record["outcome"] not in ("completed", "failed")
        or record["executedModel"]
        != (config["model"] if record["outcome"] == "completed" else None)
        or timing(record)[1] != record["elapsed_s"]
    ):
        raise ValueError("Unexpected Docker chat record")


def _expired(*_):
    raise TimeoutError("Agent deadline expired")


def participate(root, name, run, task, case, client):
    """Reserve the attempt before sending any model input. Never reroll failures."""
    folder = root / name
    record = root / f"{name}.json"
    if record.exists():
        raise FileExistsError(record)
    thread = secrets.token_hex(16)
    save(folder / "started", thread.encode())
    outcome = "failed"
    turns = None
    end = None
    start = datetime.now(UTC)
    try:
        with Workspace(run["image"]) as box:
            box.put("TASK.md", task)
            box.put("case.json", case)
            # Bound total model wait even if an HTTP peer trickles response bytes.
            previous = signal.signal(signal.SIGALRM, _expired)
            try:
                signal.setitimer(signal.ITIMER_REAL, box.remaining())
                turns = drive(box, task.decode(), client)
                end = datetime.now(UTC)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, previous)
            source, report = box.collect()
        save(folder / "solution.py", source)
        if report is not None:
            save(folder / "report.json", report)
        submit(run["image"], folder, harness="docker-chat")
        outcome = "completed"
    finally:
        end = end or datetime.now(UTC)
        write_json(
            record,
            {
                "thread": thread,
                "provider": "docker-chat",
                **run["chat"],
                "executedModel": run["chat"]["model"]
                if outcome == "completed"
                else None,
                "startedAt": start.isoformat(),
                "completedAt": end.isoformat(),
                "elapsed_s": (end - start).total_seconds(),
                "outcome": outcome,
                "image": run["image"],
                "turns": turns,
            },
        )


def run_one(root, name, *, chat):
    from problems.session import plan, prompt

    run = plan(root)[name]
    if "image" not in run or ("chat" in run) != chat:
        raise ValueError("Expected a matching Docker plan")
    folder = root / name
    allowed = {"TASK.md", "case.json"}
    if not chat:
        allowed.update(("solution.py", "report.json"))
    if folder.is_symlink() or any(
        p.name not in allowed
        or p.is_symlink()
        or not p.is_file()
        or p.stat().st_size > MAX_FILE
        for p in folder.iterdir()
    ):
        raise ValueError("Expected a pristine attempt directory")
    task = (folder / "TASK.md").read_bytes()
    expected = prompt(
        folder, run["arm"], run["multistep"], run.get("sigma"), docker=True
    )
    if (
        task != expected.encode()
        or read_json(folder / "case.json") != packet(run, 0)[0]
    ):
        raise ValueError("Changed assignment")
    if chat:
        model = run["chat"]["model"]
        if route(model) != run["chat"]:
            raise ValueError("Changed model endpoint")
        client = Chat(
            os.environ["AAB_CHAT_ENDPOINT"], model, os.environ.get("AAB_CHAT_KEY")
        )
        participate(root, name, run, task, (folder / "case.json").read_bytes(), client)
    else:
        submit(run["image"], folder, harness="host-t3")
