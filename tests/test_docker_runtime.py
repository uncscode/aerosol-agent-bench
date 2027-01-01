"""Offline execution-policy and timing regression checks."""

import json

import pytest

from aeroagentbench.evaluation import read_json
from isolation import attempt, images, runtime
from problems import session

IMAGE = "sha256:" + "a" * 64


def test_runtime_policy_and_image_required():
    args = runtime.command(IMAGE, "name", 600)
    for flag in (
        "--pull=never",
        "--read-only",
        "--network=none",
        "--cap-drop=ALL",
        "--user=10001:10001",
        "--security-opt=no-new-privileges",
        "--rm",
        "--cpus=1",
        "--memory=3g",
        "--pids-limit=128",
    ):
        assert flag in args
    assert args[-2:] == [IMAGE, "605"]
    assert not any(
        "mount" in arg or "volume" in arg or "docker.sock" in arg for arg in args
    )
    for tag in ("latest", "sha256:abc", "", "--privileged"):
        with pytest.raises(ValueError):
            runtime.command(tag, "name", 60)
    for seconds in [0, -1, 601]:
        with pytest.raises(ValueError):
            runtime.command(IMAGE, "name", seconds)


def test_transfer_window_and_no_more_tools(monkeypatch):
    t = 10
    monkeypatch.setattr(runtime.time, "monotonic", lambda: t)
    calls = []

    def docker(args, timeout, data=b"", limit=None):
        calls.append((args, timeout, data))
        return 0, b"", b""

    monkeypatch.setattr(runtime, "_docker", docker)
    with runtime.Workspace(IMAGE) as box:
        box.shell("echo hello")
        assert calls[-1][0][-2:] == ["/bin/sh", "-s"] and calls[-1][2] == b"echo hello"
        t += 599.99
        box.collect()
        assert calls[-1][1] == 5
        with pytest.raises(RuntimeError):
            box.shell("pwd")
        with pytest.raises(RuntimeError):
            box.collect()
        with pytest.raises(ValueError):
            box.get("../file")
    assert calls[-1][0] == ["rm", "-f", box.name]


def test_chat_failure_is_recorded_once_and_bound_to_attempt(tmp_path, monkeypatch):
    root = tmp_path / "private"
    monkeypatch.setenv("AAB_CHAT_ENDPOINT", "http://localhost:8080/v1/chat/completions")
    monkeypatch.setattr(images, "resolve", lambda arm: IMAGE)
    monkeypatch.setattr(runtime, "_docker", lambda *args: (0, b"", b""))
    monkeypatch.setattr(attempt.Chat, "__call__", lambda *args: "invalid")
    session.prepare(
        root, 42, multistep=True, sigma=0.25, docker=True, chat_model="test-model"
    )
    name = "chat-open-1"
    run = session.plan(root)[name]
    with pytest.raises(RuntimeError, match="Invalid model action"):
        attempt.run_one(root, name, chat=True)
    record = read_json(root / f"{name}.json")
    assert record["outcome"] == "failed" and record["executedModel"] is None
    with pytest.raises(ValueError, match="pristine"):
        attempt.run_one(root, name, chat=True)
    for key in ["thread", "image", "endpoint_sha256", "model", "provider"]:
        with pytest.raises(ValueError):
            attempt.verify_chat({**record, key: "changed"}, run, root / name)
    session.grade(root, name)
    grade = session.bound_grade(root, name, run)
    assert grade["status"] == "failed" and grade["first_native_s"] is None
    assert "started" in grade["files"]
    monkeypatch.setenv("AAB_CHAT_ENDPOINT", "http://localhost:8081/v1/chat/completions")
    with pytest.raises(ValueError, match="endpoint"):
        attempt.run_one(root, "chat-open-2", chat=True)


def test_chat_dashboard_uses_declared_model():
    from comparison.pilot import ARMS
    from reports.matrix import render

    outage = {("chat", arm, block): "not launched" for arm in ARMS for block in "12345"}
    page = render([], unavailable=outage, chat_model="test-model", docker=True)
    payload = json.loads(page.split('id="data">')[1].split("</script>")[0])
    assert payload["models"] == {"chat": "test-model"} and payload["docker"]
    assert len(payload["rows"]) == 300
