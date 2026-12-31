import json
import math
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time

from native import observe

IMPORTS = """
import json
import sys
from pathlib import Path
import numpy as np
from particula import dynamics as dyn
from particula.dynamics.properties.wall_loss_coefficient import (
    get_spherical_wall_loss_coefficient as wall,
)
from particula.dynamics.dilution import get_dilution_step as decay

assert __name__ == "__main__"
assert sys.argv == [__file__]
"""


class NativeObserveTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)
        shutil.copyfile(observe.__file__, self.work / "observe.py")
        self.first = self.work / "first.jsonl"

    def run_script(self, script, name="solution.py", failure=None):
        (self.work / name).write_text(IMPORTS + script)
        start = time()
        process = subprocess.run(
            [sys.executable, "-I", "observe.py", name],
            cwd=self.work,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if failure:
            self.assertNotEqual(process.returncode, 0)
            self.assertIn(failure, process.stderr)
        else:
            self.assertEqual(process.returncode, 0, process.stderr)
        records = json.loads((self.work / "native.json").read_text())
        for record in records:
            self.assertEqual(set(record), {"kind", "args", "value", "time"})
            self.assertLessEqual(start, record["time"])
            self.assertLessEqual(record["time"], time())
            for number in [*record["args"], record["value"], record["time"]]:
                self.assertIs(type(number), float)
                self.assertTrue(math.isfinite(number))
        return records

    def test_aliases_broadcasting_and_first_success_across_runs(self):
        records = self.run_script("""
k = dyn.get_spherical_wall_loss_coefficient(
    0.01, chamber_radius=2, settling_velocity=0, diffusion_coefficient=1e-11
)
assert k > 0
assert isinstance(json.loads(Path("first.jsonl").read_text()), float)
radius = np.array([np.inf, 0., 1.])
with np.errstate(divide="ignore", invalid="ignore"):
    assert wall(0.02, 1e-10, 0., radius).shape == (3,)
c = np.array([2e9, 5e8])  # m⁻³
out = decay(time_step=10, concentration=c, coefficient=np.array([[0.], [0.1]]))
assert out.shape == (2, 2)
c[:] = 0.
out[:] = 0.
""")
        self.assertEqual(len(records), 6)
        for record, args in zip(
            records[:2], [[0.01, 1e-11, 0, 2], [0.02, 1e-10, 0, 1]], strict=True
        ):
            expected = 6 * math.sqrt(args[0] * args[1]) / (math.pi * args[3])
            self.assertTrue(observe.matches([record], "wall", args, expected))
        self.assertEqual(len({r["time"] for r in records[2:]}), 1)
        for rate in [0, 0.1]:
            for c in [2e9, 5e8]:
                self.assertTrue(
                    observe.matches(
                        records, "dilution", [rate, c, 10], c * math.exp(-10 * rate)
                    )
                )
        probe = self.run_script(
            """
assert decay(0.1, 3e8, 0) == 3e8
raise RuntimeError("later failure")
""",
            name="probe.py",
            failure="RuntimeError: later failure",
        )
        self.assertEqual(len(probe), 1)
        self.assertTrue(observe.matches(probe, "dilution", (0.1, 3e8, 0), 3e8))
        self.assertEqual(
            [json.loads(line) for line in self.first.read_text().splitlines()],
            [records[0]["time"], probe[0]["time"]],
        )

    def test_imports_and_failed_or_nonfinite_calls_do_not_count(self):
        self.assertEqual(self.run_script(""), [])
        self.assertFalse(self.first.exists())
        records = self.run_script("""
try:
    decay(-1, 3e8, 4)
except ValueError:
    pass
else:
    raise AssertionError("expected Particula validation")
assert wall(0.01, 1e-11, 0., np.inf) == 0
""")
        self.assertEqual(records, [])
        self.assertFalse(self.first.exists())

    def test_strict_scalar_match(self):
        args = [0.01, 1e-12, 0, 1]
        record = {"kind": "wall", "args": args, "value": 1e-7, "time": 1.0}

        def matches(**changes):
            return observe.matches([record | changes], "wall", args, 1e-7)

        self.assertTrue(matches(args=[0.01, 1.00000005e-12, 0, 1], value=1.00000005e-7))
        self.assertFalse(matches(kind="dilution"))
        self.assertFalse(matches(args=args[:-1]))
        self.assertFalse(matches(args=args + [1]))
        self.assertFalse(matches(args=[0.01, 1.000001e-12, 0, 1]))
        self.assertFalse(matches(args=[0.01, 1e-12, False, 1]))
        for bad in [1.000001e-7, "1e-7", None, math.inf, math.nan, 10**400]:
            with self.subTest(value=bad):
                self.assertFalse(matches(value=bad))
