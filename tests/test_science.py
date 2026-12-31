import json
import math
import unittest
from pathlib import Path

from aeroagentbench.science import grade, reference, validate_case

CASE = Path(__file__).resolve().parents[1] / "tasks/dilution/cases/01.json"


class DilutionTests(unittest.TestCase):
    def setUp(self):
        self.case = json.loads(CASE.read_text())

    def test_chamber_solution(self):
        rows = reference(self.case)
        self.assertEqual([row["time_s"] for row in rows], [0, 300, 600, 900])
        for row, exchanges in zip(rows, [0, 0.25, 0.5, 1]):
            fraction = math.exp(-exchanges)
            self.assertTrue(
                math.isclose(row["number_m3"], 2e9 * fraction, rel_tol=1e-14)
            )
            self.assertTrue(
                math.isclose(row["tracer_kg_m3"], 1.2e-8 * fraction, rel_tol=1e-14)
            )
            self.assertEqual(row["mass_kg"], 1e-18)
        report = grade(self.case, rows)
        self.assertTrue(report["passed"])
        self.assertEqual(report["errors"], [])
        self.assertEqual(
            report["max_relative_error"],
            {"number_m3": 0, "tracer_kg_m3": 0, "mass_kg": 0},
        )
        json.dumps(report, allow_nan=False)

    def test_variable_duration_and_zero_flow(self):
        case = self.case | {"times_s": [0, 150, 600], "flows_m3_s": [0, 0.12 / 450]}
        initial, still, final = reference(case)
        self.assertEqual(still, initial | {"time_s": 150})
        self.assertTrue(math.isclose(final["number_m3"], 2e9 / math.e, rel_tol=1e-14))

    def test_large_finite_volumes(self):
        case = self.case | {"chamber_m3": 1e308, "flows_m3_s": [1e308, 0, 0]}
        expected = 2e9 * math.exp(-300)
        self.assertTrue(
            math.isclose(reference(case)[1]["number_m3"], expected, rel_tol=1e-14)
        )

    def test_invalid_case(self):
        with self.assertRaises(ValueError):
            validate_case(self.case | {"chamber_l": 120})
        for key in self.case:
            with self.subTest(missing=key), self.assertRaises(ValueError):
                validate_case({k: v for k, v in self.case.items() if k != key})
        invalid = {
            "times_s": [[], [0], [1, 5, 10, 15], [0, 5, 5, 15], [0, 5, 3, 15]],
            "flows_m3_s": [[6, 6], [6, 6, 6, 6], [6, -1, 6]],
        }
        for key, values in invalid.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    validate_case(self.case | {key: value})
        for key in self.case:
            for bad in (None, True, "1", math.nan, math.inf, 10**400, -1, 0):
                value = bad
                if key == "times_s":
                    value = [0, bad, 10, 15]
                if key == "flows_m3_s":
                    if bad == 0:
                        continue
                    value = [6, bad, 12]
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    reference(self.case | {key: value})

    def assert_rejected(self, rows):
        report = grade(self.case, rows)
        self.assertFalse(report["passed"])
        self.assertTrue(report["errors"])
        json.dumps(report, allow_nan=False)
        return report

    def test_malformed_output(self):
        rows = reference(self.case)
        first, *rest = rows
        for bad in (None, {}, "rows", rows[:-1], rows[::-1], rows + [first]):
            self.assert_rejected(bad)
        for bad in (None, [], {}, first | {"other": 0}, first | {"time_s": 1e-15}):
            self.assert_rejected([bad, *rest])
        for key in first:
            for bad in (False, None, "0", [], math.nan, math.inf, -math.inf, 10**400):
                with self.subTest(key=key, bad=bad):
                    self.assert_rejected([first | {key: bad}, *rest])

    def test_relative_tolerances(self):
        for key, limit in (
            ("number_m3", 1e-6),
            ("tracer_kg_m3", 1e-6),
            ("mass_kg", 1e-10),
        ):
            rows = reference(self.case)
            expected = rows[-1][key]
            rows[-1][key] = expected * (1 - 0.9 * limit)
            self.assertTrue(grade(self.case, rows)["passed"])
            rows[-1][key] = expected * (1 + 1.1 * limit)
            report = self.assert_rejected(rows)
            self.assertGreater(report["max_relative_error"][key], limit)

    def test_small_tracer_cannot_be_rounded_to_zero(self):
        case = json.loads(CASE.with_name("08.json").read_text())
        rows = reference(case)
        self.assertTrue(0 < rows[-1]["tracer_kg_m3"] < 1e-9)
        rows[-1]["tracer_kg_m3"] = 0
        report = grade(case, rows)
        self.assertFalse(report["passed"])
        self.assertEqual(report["max_relative_error"]["tracer_kg_m3"], 1)

    def test_mass_input_and_drift_are_independent(self):
        rows = reference(self.case)
        for row in rows:
            row["mass_kg"] *= 2
        self.assert_rejected(rows)

        rows = reference(self.case)
        rows[0]["mass_kg"] *= 1 - 8e-11
        rows[-1]["mass_kg"] *= 1 + 8e-11
        report = self.assert_rejected(rows)
        self.assertGreater(report["max_relative_error"]["mass_kg"], 1e-10)

    def test_tolerance_limits_are_inclusive(self):
        case = self.case | {
            "number_m3": 10**6,
            "tracer_kg_m3": 10**6,
            "mass_kg": 10**10,
        }
        rows = reference(case)
        for key in ("number_m3", "tracer_kg_m3", "mass_kg"):
            rows[0][key] += 1
        self.assertTrue(grade(case, rows)["passed"])

    def test_unbounded_mass_error(self):
        rows = reference(self.case)
        for value in (0, 1e308):
            rows[0]["mass_kg"] = value
            report = self.assert_rejected(rows)
            self.assertIsNone(report["max_relative_error"]["mass_kg"])
