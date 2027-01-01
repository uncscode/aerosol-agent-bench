"""Build local, per-condition CPU images from clean, allowlisted contexts."""

import argparse
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
import tomllib
from importlib.metadata import distributions
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCK = ROOT / "comparison/packages.txt"
BASE_LOCK = ROOT / "uv.lock"
RECIPE = HERE / "Dockerfile"
RUNNER = ROOT / "problems/runner.py"
DOMAINS = {
    "particula": "particula",
    "pysdm": "PySDM",
    "pyrcel": "pyrcel",
    "pypartmc": "PyPartMC",
}
ARMS = ("general", *DOMAINS, "open")
LABEL = "org.aeroagentbench.contract"


def _packages(arm):
    if arm not in ARMS:
        raise ValueError(f"Unknown condition: {arm}")
    return tuple(DOMAINS) if arm == "open" else (() if arm == "general" else (arm,))


def _pins():
    pins = dict(line.split("==") for line in LOCK.read_text().splitlines())
    packages = tomllib.loads(BASE_LOCK.read_text())["package"]
    (pins["particula"],) = (p["version"] for p in packages if p["name"] == "particula")
    return pins


def contract(arm):
    """Bind the condition, image recipe, pins and submitted-code runner."""
    _packages(arm)
    state = hashlib.sha256(arm.encode())
    for path in (RECIPE, Path(__file__), RUNNER, LOCK, BASE_LOCK):
        state.update(hashlib.sha256(path.read_bytes()).digest())
    return state.hexdigest()


def _tag(arm):
    return f"aeroagentbench/{arm}:{contract(arm)[:16]}"


def resolve(arm):
    """Resolve locally without pulling, building or starting a model timer."""
    raw = subprocess.check_output(["docker", "image", "inspect", _tag(arm)])
    (image,) = json.loads(raw)
    config = image["Config"]
    if (
        not re.fullmatch("sha256:[0-9a-f]{64}", image["Id"])
        or (config.get("Labels") or {}).get(LABEL) != contract(arm)
        or config["User"] != "10001:10001"
        or config["WorkingDir"] != "/work"
        or config.get("Entrypoint")
        or config.get("Volumes")
        or image["Os"] != "linux"
        or image["Architecture"] != "amd64"
    ):
        raise ValueError(f"Unexpected Docker image for {arm}")
    return image["Id"]


def _stage(folder, arm, offline):
    pins = _pins()
    required = ("numpy", "scipy", *_packages(arm))
    site = folder / "site"
    # Only dependencies from a fresh target enter the image. Never copy the
    # checkout, a participant directory, the host venv or a live peer overlay.
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--quiet",
            "--python",
            sys.executable,
            "--target",
            str(site),
            "--link-mode",
            "copy",
            "--constraints",
            str(LOCK),
            *(["--offline"] if offline else []),
            *(f"{name}=={pins[name]}" for name in required),
        ],
        check=True,
    )
    installed = {
        re.sub(r"[-_.]+", "-", p.name.lower()): p.version
        for p in distributions(path=[str(site)])
    }
    if (
        any(pins.get(k) != v for k, v in installed.items())
        or not set(required) <= installed.keys()
        or DOMAINS.keys() & installed.keys() != set(_packages(arm))
    ):
        raise ValueError(f"Unexpected dependencies for {arm}")
    # Generated CLI launchers contain the build interpreter's absolute path.
    if (site / "bin").exists():
        shutil.rmtree(site / "bin")
    (site / ".lock").unlink(missing_ok=True)
    for cache in site.rglob("__pycache__"):
        shutil.rmtree(cache)
    shutil.copyfile(RECIPE, folder / "Dockerfile")
    shutil.copyfile(RUNNER, folder / "runner.py")
    subprocess.run(["chmod", "-R", "a+rX", str(folder)], check=True)
    return installed


_VERIFY = """
import importlib, importlib.metadata, importlib.util, json, re, sys
pins, modules = json.load(sys.stdin)
if sys.version_info[:3] != (3, 12, 12):
    raise ValueError('Unexpected Python version')
found = {re.sub(r'[-_.]+','-',p.name.lower()):p.version for p in importlib.metadata.distributions()}
found.pop('pip',None)
if found != pins:
    raise ValueError(f'Unexpected runtime versions: {found.items() ^ pins.items()}')
for name, expected in modules.items():
    if expected:
        importlib.import_module(name)
    elif importlib.util.find_spec(name) is not None:
        raise ValueError(f'Unexpected import {name}')
"""


def build(arm, offline=False):
    """Install and check the exact dependency closure before tagging an image."""
    if (
        sys.version_info[:3] != (3, 12, 12)
        or platform.system() != "Linux"
        or platform.machine() != "x86_64"
    ):
        raise ValueError("Use the Linux x86-64 project venv with Python 3.12.12")
    with TemporaryDirectory() as tmp:
        context = Path(tmp) / "context"
        context.mkdir()
        pins = _stage(context, arm, offline)
        iid = Path(tmp) / "image"
        subprocess.run(
            [
                "docker",
                "build",
                "--platform=linux/amd64",
                "--network=none",
                "--load",
                "--label",
                f"{LABEL}={contract(arm)}",
                "--iidfile",
                str(iid),
                str(context),
            ],
            check=True,
        )
        image = iid.read_text().strip()
        modules = {
            "numpy": True,
            "scipy": True,
            **{m: k in _packages(arm) for k, m in DOMAINS.items()},
        }
        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--pull=never",
                "--network=none",
                "--read-only",
                "--tmpfs=/tmp:rw,nosuid,nodev,size=256m",
                "--cpus=1",
                "--memory=2g",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "-i",
                image,
                "/usr/local/bin/python",
                "-I",
                "-c",
                _VERIFY,
            ],
            input=json.dumps([pins, modules]).encode(),
            check=True,
            timeout=120,
        )
        subprocess.run(["docker", "tag", image, _tag(arm)], check=True)
        return resolve(arm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, action="append")
    parser.add_argument(
        "--offline", action="store_true", help="Use only cached Python artifacts"
    )
    args = parser.parse_args()
    for arm in args.arm or ARMS:
        print(arm, build(arm, args.offline), flush=True)


if __name__ == "__main__":
    main()
