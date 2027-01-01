"""Offline public probes of the actual runtime. Run after the one-time build."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .images import ARMS, DOMAINS, resolve
from .runtime import Workspace, execute

EXAMPLES = {
    "particula": """from particula.dynamics import get_volume_dilution_coefficient
result['particula'] = float(get_volume_dilution_coefficient(0.12, 0.0001))""",
    "pysdm": """from PySDM.physics.hygroscopicity import KappaKoehler
from types import SimpleNamespace
c = SimpleNamespace(Rv=8.314472/0.018, rho_w=1000)
result['pysdm'] = float(KappaKoehler.RH_eq(c, 2e-7, 293., 0.3, (5e-8)**3, 0.073))""",
    "pyrcel": """from pyrcel.thermo import es
result['pyrcel'] = float(es(20.))""",
    "pypartmc": """import PyPartMC as pm
env = pm.EnvState(dict(rel_humidity=0., latitude=0., longitude=0., altitude=0., start_time=0., start_day=0))
env.set_temperature(293.)
result['pypartmc'] = 293.""",
}
CHECK = """
set -eu
test "$(id -u)" = 10001
test "$(pwd)" = /work
test -z "$(ls -A)"
test ! -e /tmp/previous
test ! -e /var/run/docker.sock
test ! -w /opt/bench
test ! -w /usr/local/lib/python3.12/site-packages
test "$(ls /sys/class/net)" = lo
touch /tmp/previous /work/previous
"""


def probe(arm):
    image = resolve(arm)
    expected = set(DOMAINS) if arm == "open" else set(DOMAINS) & {arm}
    with Workspace(image, 60) as box:
        if box.shell(CHECK)[0]:
            raise RuntimeError(f"Invalid execution environment for {arm}")
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        source = """def solve(key, inputs):
    import numpy, scipy, os
    from importlib.util import find_spec
    assert not os.path.exists('/tmp/previous') and not os.path.exists('previous')
    result = {'general': float(numpy.sqrt(4))}
"""
        for name, module in DOMAINS.items():
            source += f"    assert (find_spec({module!r}) is not None) == {name in expected}\n"
            if name in expected:
                source += "".join(
                    f"    {line}\n" for line in EXAMPLES[name].splitlines()
                )
        (path / "solution.py").write_text(source + "    return result\n")
        (path / "case.json").write_text(json.dumps({"01": {"inputs": {}}}))
        rows, events = execute(image, path)
        observed = {
            name.split(".")[0].lower() for name in events["calls"].get("01", [])
        }
        if set(rows.get("01", {})) != expected | {"general"} or observed != expected:
            raise RuntimeError(
                f"{arm} qualification failed, observed {observed}: {(path / 'log').read_text()}"
            )
    print(arm, image, "passed", flush=True)


def main():
    for arm in ARMS:
        probe(arm)
    try:
        with Workspace(resolve("general"), 2) as box:
            box.shell("sleep 10")
    except (TimeoutError, subprocess.TimeoutExpired):
        if (
            subprocess.run(
                ["docker", "container", "inspect", box.name],
                check=False,
                capture_output=True,
            ).returncode
            == 0
        ):
            raise RuntimeError("Expired container remains") from None
    else:
        raise RuntimeError("Deadline was not enforced")
    print("Deadline and cleanup passed")


if __name__ == "__main__":
    main()
