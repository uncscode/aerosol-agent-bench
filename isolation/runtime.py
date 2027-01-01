"""Fresh, offline Docker workspaces. Never mount a host directory or daemon socket."""

import math
import os
import re
import secrets
import selectors
import subprocess
import time
from pathlib import Path

from aeroagentbench.evaluation import digest, read_json, write_json

CAPTURE_SECONDS = 5
MAX_FILE = 2 * 1024 * 1024
PYTHON = "/usr/local/bin/python"
RUN = [PYTHON, "-I", "/opt/bench/runner.py", "solution.py"]
INPUTS = {"TASK.md", "case.json", "solution.py"}
OUTPUTS = {"solution.py", "report.json", "results.json", "events.json", "first.jsonl"}
# Do not use docker cp or extract an archive produced by participant code.
READ = """
import os, stat, sys
try:
    fd = os.open(sys.argv[1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
except FileNotFoundError:
    sys.exit(44)
s = os.fstat(fd)
if not stat.S_ISREG(s.st_mode) or s.st_size > int(sys.argv[2]):
    sys.exit(45)
sys.stdout.buffer.write(os.fdopen(fd,'rb').read(int(sys.argv[2])+1))
"""
WRITE = "import sys; open(sys.argv[1],'xb').write(sys.stdin.buffer.read())"


def command(image, name, seconds):
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ValueError("Expected an immutable image ID")
    if not 0 < seconds <= 600:
        raise ValueError("Invalid workspace lifespan")
    return [
        "run",
        "--name",
        name,
        "--detach",
        "--rm",
        "--pull=never",
        "--label",
        "aeroagentbench=attempt",
        "--network=none",
        "--read-only",
        "--user=10001:10001",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--cpus=1",
        "--memory=3g",
        "--memory-swap=3g",
        "--pids-limit=128",
        "--ulimit",
        "nofile=1024:1024",
        "--ulimit",
        "core=0",
        "--tmpfs",
        "/work:rw,nosuid,nodev,noexec,size=32m,uid=10001,gid=10001,mode=0700",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,noexec,size=192m,mode=1777",
        "--log-driver=none",
        "--workdir=/work",
        "--entrypoint=/bin/sleep",
        image,
        str(math.ceil(seconds) + CAPTURE_SECONDS),
    ]


def _docker(args, timeout, data=b"", limit=MAX_FILE):
    """Bound the client pipes while streaming stdin. Never invoke a host shell."""
    deadline = time.monotonic() + timeout
    # Do not inject Docker client proxy settings, credentials or context variables.
    env = {"PATH": os.defpath, "HOME": "/nonexistent", "DOCKER_CONFIG": "/nonexistent"}
    with (
        subprocess.Popen(
            ["docker", *args],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as p,
        selectors.DefaultSelector() as sel,
    ):
        out, err = bytearray(), bytearray()
        pending = memoryview(data)
        sel.register(p.stdout, selectors.EVENT_READ, out)
        sel.register(p.stderr, selectors.EVENT_READ, err)
        if pending:
            sel.register(p.stdin, selectors.EVENT_WRITE)
        else:
            p.stdin.close()
        try:
            while sel.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Docker execution exceeded its budget")
                for key, _ in sel.select(remaining):
                    if key.fileobj is p.stdin:
                        try:
                            pending = pending[os.write(key.fd, pending[:4096]) :]
                        except BrokenPipeError:
                            pending = b""
                        if not pending:
                            sel.unregister(p.stdin)
                            p.stdin.close()
                    else:
                        block = os.read(key.fd, 65536)
                        if not block:
                            sel.unregister(key.fd)
                        key.data.extend(block)
                        if len(out) + len(err) > limit:
                            raise ValueError("Docker output exceeded its byte limit")
            p.wait(timeout=max(0, deadline - time.monotonic()))
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
    return p.returncode, bytes(out), bytes(err)


class Workspace:
    def __init__(self, image, seconds=600):
        self.image = image
        self.seconds = seconds
        self.finished = False
        self.name = "aab-" + secrets.token_hex(16)
        self.deadline = None

    def remaining(self):
        if self.deadline is None:
            raise RuntimeError("No active Docker workspace")
        seconds = self.deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("Attempt expired")
        return seconds

    def __enter__(self):
        if self.deadline is not None:
            raise RuntimeError("Workspace already active")
        args = command(self.image, self.name, self.seconds)
        self.deadline = time.monotonic() + self.seconds
        try:
            code, _, err = _docker(args, min(30, self.remaining()))
            if code:
                raise RuntimeError(
                    "Cannot start evaluation container: "
                    + err.decode(errors="replace")[:500]
                )
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.deadline is None:
            return
        self.deadline = None
        code, _, err = _docker(["rm", "-f", self.name], 20)
        if code and b"No such container" not in err:
            raise RuntimeError("Could not remove Docker workspace " + self.name)

    def __exit__(self, *exc):
        self.close()

    def _exec(self, argv, data=b"", limit=MAX_FILE):
        return _docker(["exec", "-i", self.name, *argv], self.remaining(), data, limit)

    def put(self, name, data):
        if name not in INPUTS or len(data) > MAX_FILE:
            raise ValueError("Invalid workspace input")
        code, _, _ = self._exec([PYTHON, "-I", "-S", "-c", WRITE, name], data)
        if code:
            raise ValueError("Cannot stage " + name)

    def get(self, name, *, optional=False):
        if name not in OUTPUTS | INPUTS:
            raise ValueError("Invalid workspace output")
        code, out, _ = self._exec([PYTHON, "-I", "-S", "-c", READ, name, str(MAX_FILE)])
        if optional and code == 44:
            return None
        if code:
            raise ValueError("Missing or invalid " + name)
        return out

    def collect(self):
        """Close the tool channel and allow a bounded post-submit transfer."""
        if self.finished or self.deadline is None:
            raise RuntimeError("No active attempt")
        self.finished = True
        self.deadline = time.monotonic() + CAPTURE_SECONDS
        return self.get("solution.py"), self.get("report.json", optional=True)

    def shell(self, command):
        if self.finished:
            raise RuntimeError("Attempt already submitted")
        # Only the container shell receives model text, never docker's argv.
        code, out, err = self._exec(
            ["/bin/sh", "-s"], command.encode(), limit=256 * 1024
        )
        return code, (out + err).decode(errors="replace")

    def run(self):
        code, out, err = self._exec(RUN)
        if code:
            raise ValueError(
                f"Runner exited {code}: " + err.decode(errors="replace")[-500:]
            )
        return out + err


def save(path, data):
    # Host-owned, fixed paths only. Never follow or replace existing output.
    with path.open("xb") as f:
        f.write(data)


def trace_data(path):
    record = read_json(path)
    if not isinstance(record, dict) or "calls" not in record:
        raise ValueError("Expected runner trace")
    imports, calls = record.get("imports"), record.get("calls")
    if (
        not isinstance(imports, list)
        or not isinstance(calls, dict)
        or not all(
            isinstance(seq, list) and all(isinstance(s, str) for s in seq)
            for seq in [imports, *calls.values()]
        )
    ):
        raise ValueError("Invalid runner trace")
    return record


def execute(image, folder, *, seconds=60):
    """Run a submitted program in a pristine container, including on original input."""
    inputs = {
        name: (folder / name).read_bytes() for name in ("solution.py", "case.json")
    }
    with Workspace(image, seconds) as box:
        for name, data in inputs.items():
            box.put(name, data)
        log = box.run()
        for name, data in inputs.items():
            if box.get(name) != data:
                raise ValueError("Input changed during execution")
        outputs = {
            name: box.get(name, optional=name == "first.jsonl")
            for name in ("results.json", "events.json", "first.jsonl")
        }
    for name, data in outputs.items():
        if data is not None:
            save(folder / name, data)
    save(folder / "log", log)
    results = read_json(folder / "results.json")
    if not isinstance(results, dict) or len(results) > 10:
        raise ValueError("Expected a result per problem")
    return results, trace_data(folder / "events.json")


def replay(image: str, path: Path, folder: Path, data: dict):
    path.mkdir(mode=0o700)
    write_json(path / "case.json", data)
    save(path / "solution.py", (folder / "solution.py").read_bytes())
    return execute(image, path)


def submit(image, folder, *, harness, seconds=60):
    """Publish the execution receipt last, after validating the captured files."""
    execute(image, folder, seconds=seconds)
    report = folder / "report.json"
    receipt = {
        "backend": "docker",
        "image": image,
        "harness": harness,
        "case": digest(folder / "case.json"),
        "solution": digest(folder / "solution.py"),
        "results": digest(folder / "results.json"),
        "report": digest(report) if report.exists() else None,
    }
    write_json(folder / "execution.json", receipt)
    return receipt
