import json
import math
import runpy
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from aeroagentbench.lognormal import grade, validate_case

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks/lognormal"
FIXTURE = ROOT / "tests/fixtures/lognormal"


class LognormalTests(unittest.TestCase):
    def setUp(self):
        # With this log variance the kth moment is Dg^k times 1.5^(k²).
        gsd = math.exp(math.sqrt(2 * math.log(1.5)))
        self.mode = {"number_m3": 1e7, "dg_m": 1e-7, "gsd": gsd, "density_kg_m3": 3000}
        second = {"number_m3": 5e6, "dg_m": 2e-7, "gsd": gsd, "density_kg_m3": 1500}
        self.case = {"modes": [self.mode, second]}
        surface = math.pi * 1e-7 * 1.5**4
        mass = math.pi * 5e-12 * 1.5**9
        self.rows = [
            {"number_m3": n, "surface_m2_m3": k * surface, "mass_kg_m3": k * mass}
            for n, k in [(1e7, 1), (5e6, 2), (1.5e7, 3)]
        ]

    def test_si_moments_and_totals(self):
        report = grade(self.case, self.rows)
        self.assertTrue(report["passed"], report)
        self.assertLess(max(report["max_relative_error"].values()), 1e-13)
        for row in self.rows:
            for key, target in row.items():
                row[key] = target * (1 - 0.9e-6)
                self.assertTrue(grade(self.case, self.rows)["passed"])
                row[key] = target * (1 + 1.1e-6)
                report = self.rejected(self.rows)
                self.assertGreater(report["max_relative_error"][key], 1e-6)
                row[key] = target

    def rejected(self, rows):
        report = grade(self.case, rows)
        self.assertFalse(report["passed"])
        self.assertTrue(report["errors"])
        json.dumps(report, allow_nan=False)
        return report

    def test_invalid_results(self):
        first, *rest = self.rows
        for rows in (None, {}, rest, self.rows[::-1], [*self.rows, first]):
            self.rejected(rows)
        for row in (None, [], {}, first | {"extra": 1}):
            self.rejected([row, *rest])
        for key in first:
            for bad in (True, None, "1", [], math.nan, math.inf, -math.inf, 10**400, 0):
                self.rejected([first | {key: bad}, *rest])
        report = self.rejected([first | {"mass_kg_m3": 1.79e308}, *rest])
        self.assertIsNone(report["max_relative_error"]["mass_kg_m3"])

    def test_invalid_cases(self):
        for case in (None, [], {}, self.case | {"extra": 1}):
            with self.assertRaises(ValueError):
                validate_case(case)
        for modes in ([], None, {}, [1], [self.mode, {}]):
            with self.assertRaises(ValueError):
                validate_case({"modes": modes})
        for key in self.mode:
            wrong = self.mode.copy()
            wrong["unknown"] = wrong.pop(key)
            with self.assertRaises(ValueError):
                validate_case({"modes": [wrong]})
            for bad in (True, None, "1", [], math.nan, math.inf, 10**400, 0, -1):
                with self.assertRaises(ValueError):
                    validate_case({"modes": [self.mode | {key: bad}]})
        for change in ({"dg_um": 1}, {"gsd": 1}, {"gsd": 1e300}, {"dg_m": 1e-300}):
            with self.assertRaises(ValueError):
                validate_case({"modes": [self.mode | change]})

    def test_public_fixture(self):
        (TASK / "prompt.md").read_text().format(
            workspace="work", python="python", command="python solution.py"
        )
        paths = [TASK / f"cases/{i:02}.json" for i in range(1, 9)] + [
            TASK / "replay.json"
        ]
        cases = [json.loads(path.read_text()) for path in paths]
        self.assertEqual(len({json.dumps(c, sort_keys=True) for c in cases}), 9)
        for path, case in zip(paths, cases):
            with self.subTest(path=path), TemporaryDirectory() as folder, chdir(folder):
                validate_case(case)
                Path("case.json").write_text(path.read_text())
                runpy.run_path(str(FIXTURE / "solution.py"), run_name="__main__")
                rows = json.loads(Path("results.json").read_text())
                report = grade(case, rows)
                self.assertTrue(report["passed"], report)
                with Image.open("figure.png", formats=["PNG"]) as figure:
                    figure.load()
