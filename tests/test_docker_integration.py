"""Explicit local integration only. A scripted text participant uses real Docker."""

import json
import os
import subprocess

import pytest

from aeroagentbench.evaluation import read_json, write_json
from isolation import attempt, images, runtime
from problems import catalog, session

pytestmark = pytest.mark.skipif(
    os.environ.get("AAB_TEST_DOCKER") != "1", reason="Local Docker images required"
)


def test_chat_and_replays(tmp_path, monkeypatch):
    monkeypatch.setenv("AAB_CHAT_ENDPOINT", "http://127.0.0.1:4444/v1/chat/completions")
    monkeypatch.delenv("AAB_CHAT_KEY", raising=False)
    root = tmp_path / "private"
    session.prepare(
        root, 123, multistep=True, sigma=0.25, docker=True, chat_model="fixture"
    )
    runs = session.plan(root)
    assert len(runs) == 30
    name = "chat-general-1"
    commands = iter(
        [
            {"command": "ls -A; touch marker"},
            {
                "command": """cat > solution.py <<'EOF'
import json, pathlib
assert not pathlib.Path('marker').exists()
packet = json.loads(pathlib.Path('case.json').read_text())
def solve(key, inputs):
    return dict.fromkeys(packet[key]['outputs'], 1.0)
EOF
echo '{}' > report.json"""
            },
            {"submit": True},
        ]
    )

    def reply(self, messages, timeout):
        assert self.model == "fixture" and 0 < timeout <= 600
        if len(messages) == 4:
            assert json.loads(messages[-1]["content"])["output"].splitlines() == [
                "TASK.md",
                "case.json",
            ]
        assert str(root) not in str(messages)
        return json.dumps(next(commands))

    monkeypatch.setattr(attempt.Chat, "__call__", reply)
    attempt.run_one(root, name, chat=True)
    with pytest.raises(ValueError, match="pristine"):
        attempt.run_one(root, name, chat=True)
    session.grade(root, name)
    g = session.bound_grade(root, name, runs[name])
    assert not g["errors"] and g["status"] == "scored"
    assert sum(row["reproducibility"] for row in g["cases"].values()) == 10
    assert g["image"] == images.resolve("general")
    for i in (0, 1):
        path = root / "grades" / name / str(i)
        assert read_json(path / "case.json") == catalog.packet(runs[name], i)[0]
        assert read_json(path / "results.json") == read_json(
            root / name / "results.json"
        )


def test_host_submission(tmp_path):
    root = tmp_path / "t3"
    session.prepare(root, 42, docker=True, astra_only=True)
    name = "astra-particula-1"
    (root / name / "solution.py").write_text("def solve(key,inputs): return {}")
    write_json(root / name / "report.json", {})
    attempt.run_one(root, name, chat=False)
    proof = read_json(root / name / "execution.json")
    assert proof["harness"] == "host-t3" and proof["image"] == images.resolve(
        "particula"
    )


def test_actual_runtime_policy_and_failure_cleanup(monkeypatch):
    monkeypatch.setenv("AAB_FIXTURE", "private")
    with (
        pytest.raises(ValueError, match="byte limit"),
        runtime.Workspace(images.resolve("general"), 30) as box,
    ):
        info = json.loads(
            subprocess.check_output(["docker", "container", "inspect", box.name])
        )[0]
        config = info["HostConfig"]
        assert not config["Binds"] and not config["Privileged"]
        assert config["ReadonlyRootfs"] and config["NetworkMode"] == "none"
        assert config["NanoCpus"] == 10**9 and config["PidsLimit"] == 128
        assert config["Memory"] == 3 * 2**30 and config["CapDrop"] == ["ALL"]
        assert config["SecurityOpt"] == ["no-new-privileges"]
        assert box.shell('test -z "$AAB_FIXTURE"')[0] == 0
        box.shell("ln -s case.json report.json; mkfifo results.json")
        for name in ["report.json", "results.json"]:
            with pytest.raises(ValueError, match="invalid"):
                box.get(name)
        box.shell("head -c 300000 /dev/zero")
    assert not subprocess.check_output(
        ["docker", "ps", "--all", "--quiet", "--filter", f"name={box.name}"]
    )
