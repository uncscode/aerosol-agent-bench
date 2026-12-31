import json
import math
import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from aeroagentbench import observe

CASE = {
    "chamber_m3": 0.06,
    "sample_m3": 0.00025,
    "number_m3": 1e6,
    "tracer_kg_m3": 2e-9,
    "mass_kg": 1e-18,
    "times_s": [0, 60, 180],
    "flows_m3_s": [0.0002, 0],
}
ROWS = [
    {
        "time_s": time,
        "number_m3": 1e6 * factor,
        "tracer_kg_m3": 2e-9 * factor,
        "mass_kg": 1e-18,
    }
    for time, factor in [(0, 1), (60, math.exp(-0.2)), (180, math.exp(-0.2))]
]

SETUP = """
import json
import sys
from pathlib import Path
import particula as par

assert __name__ == "__main__" and sys.argv == ["solution.py"]
case = json.loads(Path("case.json").read_text())

def make_aerosol(slots=1, gases=1, partitioning=False):
    return par.Aerosol(
        particles=par.particles.create_resolved_particle_data(
            masses=[case["mass_kg"]] * slots, density=1000.0,
            population=[250.0] * slots, volume=0.00025,
        ),
        gas=par.gas.GasData(
            ["tracer", "other"][:gases], [0.04] * gases,
            [[2e-9] * gases], [partitioning] * gases,
        ),
        environment=par.gas.EnvironmentData([298], [101325], [[0.0] * gases]),
    )

process = par.dynamics.Dilution(par.dynamics.DilutionStrategy(0.0002 / 0.06))
"""


def run_observer(script):
    with TemporaryDirectory() as directory:
        work = Path(directory)
        (work / "case.json").write_text(json.dumps(CASE))
        (work / "solution.py").write_text(SETUP + script)
        subprocess.run(
            [sys.executable, "-I", str(Path(observe.__file__).resolve())],
            cwd=work,
            check=True,
        )
        return json.loads((work / "native.json").read_text())


class ObserveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace = run_observer("""
aerosol = make_aerosol()
assert process.execute(aerosol, 60, sub_steps=3) is aerosol
par.dynamics.Dilution(par.dynamics.DilutionStrategy(0)).execute(
    aerosol=aerosol, time_step=120, context=None
)
""")

    def test_native_intervals(self):
        self.assertEqual(observe.check_native(CASE, ROWS, self.trace), [])

    def test_unsupported_layout_or_strategy(self):
        calls = run_observer("""
process.execute(make_aerosol(slots=2), 60)
process.execute(make_aerosol(gases=2), 60)
process.execute(make_aerosol(partitioning=True), 60)
discrete = make_aerosol()
discrete.particles.distribution_type = "discrete"
process.execute(discrete, 60)
class Custom:
    coefficient = process.dilution_strategy.coefficient
    step = process.dilution_strategy.step

par.dynamics.Dilution(Custom()).execute(make_aerosol(), 60)
""")
        self.assertEqual(len(calls), 5)
        for call in calls:
            with self.subTest(call=call):
                self.assertTrue(observe.check_native(CASE, ROWS, [call, self.trace[1]]))

    def test_wrong_schedule_or_state(self):
        for key in ("time_step_s", "coefficient_per_s"):
            with self.subTest(key=key):
                trace = deepcopy(self.trace)
                trace[0][key] *= 60
                self.assertTrue(observe.check_native(CASE, ROWS, trace))
        for index, side in [(0, "before"), (0, "after"), (1, "before"), (1, "after")]:
            for key in ("number_m3", "tracer_kg_m3", "mass_kg", "volume_m3"):
                with self.subTest(index=index, side=side, key=key):
                    trace = deepcopy(self.trace)
                    trace[index][side][key] *= 1.01
                    self.assertTrue(observe.check_native(CASE, ROWS, trace))

    def test_relative_tolerances(self):
        for key, tol in [
            ("number_m3", 1e-6),
            ("tracer_kg_m3", 1e-6),
            ("mass_kg", 1e-10),
        ]:
            with self.subTest(key=key):
                trace = deepcopy(self.trace)
                trace[0]["before"][key] *= 1 + tol / 2
                self.assertEqual(observe.check_native(CASE, ROWS, trace), [])
                trace[0]["before"][key] *= 1 + tol
                self.assertTrue(observe.check_native(CASE, ROWS, trace))

    def test_malformed_evidence(self):
        for bad in (None, {}, [], self.trace[:1], self.trace * 2, [None, {}]):
            with self.subTest(bad=bad):
                self.assertTrue(observe.check_native(CASE, ROWS, bad))
        for bad in (None, {}, [], "1", True, math.nan, math.inf, 10**400):
            with self.subTest(bad=bad):
                trace = deepcopy(self.trace)
                trace[0]["before"]["number_m3"] = bad
                self.assertTrue(observe.check_native(CASE, ROWS, trace))
                trace[0]["before"] = bad
                self.assertTrue(observe.check_native(CASE, ROWS, trace))
