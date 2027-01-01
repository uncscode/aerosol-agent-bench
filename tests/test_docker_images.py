"""Check local image contracts without Docker, external packages, or private cases."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from comparison.pilot import ARMS, PACKAGES
from isolation import images
from problems.runner import DOMAINS


def test_six_distinct_contracts_match_the_benchmark():
    assert set(images.ARMS) == ARMS.keys()
    assert set(images.DOMAINS.values()) == set(DOMAINS)
    assert {arm: images._packages(arm) for arm in PACKAGES} == {
        arm: (arm,) for arm in PACKAGES
    }
    assert images._packages("general") == ()
    assert set(images._packages("open")) == PACKAGES.keys()
    assert len({images.contract(arm) for arm in ARMS}) == 6
    assert images._pins()["particula"] == "0.6.0"
    with pytest.raises(ValueError, match="condition"):
        images.resolve("other")


@pytest.mark.parametrize("source", ["RUNNER", "RECIPE", "LOCK", "BASE_LOCK"])
def test_changed_inputs_invalidate_tags(tmp_path, monkeypatch, source):
    before = images._tag("open")
    changed = tmp_path / "changed"
    changed.write_bytes(getattr(images, source).read_bytes() + b"\n")
    monkeypatch.setattr(images, source, changed)
    assert images._tag("open") != before


def test_resolve_returns_only_current_nonroot_image_id(monkeypatch):
    expected = "sha256:" + "3" * 64
    config = {
        "User": "10001:10001",
        "WorkingDir": "/work",
        "Labels": {images.LABEL: images.contract("particula")},
    }
    record = {"Os": "linux", "Architecture": "amd64", "Config": config, "Id": expected}

    def inspect(command):
        assert command == ["docker", "image", "inspect", images._tag("particula")]
        return json.dumps([record])

    monkeypatch.setattr(images.subprocess, "check_output", inspect)
    assert images.resolve("particula") == expected
    for key, invalid in (
        ("User", "0"),
        ("WorkingDir", "/"),
        ("Labels", {images.LABEL: images.contract("open")}),
        ("Volumes", {"/work": {}}),
        ("Entrypoint", ["sh"]),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(config, key, invalid)
            with pytest.raises(ValueError, match="image"):
                images.resolve("particula")
    record["Id"] = "some:tag"
    with pytest.raises(ValueError, match="image"):
        images.resolve("particula")


def test_staged_context_and_transitive_pins(monkeypatch, tmp_path):
    pins = images._pins()
    env = {k: pins[k] for k in ("numpy", "scipy", "particula", "pint")}

    def install(command, check):
        assert check
        if command[0] == "chmod":
            return
        assert command[:3] == ["uv", "pip", "install"]
        assert "--offline" in command
        assert command[command.index("--constraints") + 1] == str(images.LOCK)
        assert command[-3:] == [
            f"{key}=={pins[key]}" for key in ("numpy", "scipy", "particula")
        ]
        site = Path(command[command.index("--target") + 1])
        (site / "bin").mkdir(parents=True)
        (site / "bin" / "launcher").write_text("#!/host/path")
        (site / "__pycache__").mkdir()
        (site / ".lock").touch()

    def installed(path):
        assert len(path) == 1
        return [SimpleNamespace(name=key, version=value) for key, value in env.items()]

    monkeypatch.setattr(images.subprocess, "run", install)
    monkeypatch.setattr(images, "distributions", installed)
    context = tmp_path / "context"
    context.mkdir()
    assert images._stage(context, "particula", True) == env
    assert sorted(p.name for p in context.rglob("*")) == [
        "Dockerfile",
        "runner.py",
        "site",
    ]
    assert (context / "runner.py").read_bytes() == images.RUNNER.read_bytes()
    for key, value in (("pint", "0.0"), ("unlocked", "1"), ("pysdm", pins["pysdm"])):
        with monkeypatch.context() as patch:
            patch.setitem(env, key, value)
            with pytest.raises(ValueError, match="dependencies"):
                images._stage(tmp_path / key, "particula", True)


@pytest.mark.parametrize("valid", [False, True])
def test_only_tag_after_local_runtime_check(monkeypatch, valid):
    image = "sha256:" + "d" * 64
    calls = []

    def docker(command, *, check, **kwargs):
        assert check and command[0] == "docker"
        calls.append(command[1])
        if command[1] == "build":
            assert "--network=none" in command and "--load" in command
            assert "--push" not in command
            assert f"{images.LABEL}={images.contract('particula')}" in command
            Path(command[command.index("--iidfile") + 1]).write_text(image)
        elif command[1] == "run":
            assert "--network=none" in command and "--read-only" in command
            assert "--pull=never" in command and image in command
            pins, modules = json.loads(kwargs["input"])
            assert pins == {"particula": "0.6.0"}
            assert {key for key, flag in modules.items() if flag} == {
                "numpy",
                "scipy",
                "particula",
            }
            if not valid:
                raise RuntimeError("runtime check failed")
        else:
            assert command == ["docker", "tag", image, images._tag("particula")]

    monkeypatch.setattr(images, "sys", SimpleNamespace(version_info=(3, 12, 12)))
    monkeypatch.setattr(images.platform, "system", lambda: "Linux")
    monkeypatch.setattr(images.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(images, "_stage", lambda *args: {"particula": "0.6.0"})
    monkeypatch.setattr(images.subprocess, "run", docker)
    monkeypatch.setattr(images, "resolve", lambda arm: image)
    if valid:
        assert images.build("particula") == image
        assert calls == ["build", "run", "tag"]
    else:
        with pytest.raises(RuntimeError, match="runtime check"):
            images.build("particula")
        assert calls == ["build", "run"]
