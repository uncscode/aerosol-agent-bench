"""Checks for the local wall-loss versus ventilation design contrast."""

import json
import math
import sys
from statistics import NormalDist
from types import SimpleNamespace

import pytest

from problems.power import main, power, simulate


def test_tracer_half_power_and_noise_limits():
    # At half power the alternative median sits at the null critical value.
    sigma = (900 * 0.0004) / (math.sqrt(1.25) * NormalDist().inv_cdf(0.95))
    assert power(sigma) == pytest.approx(0.5)
    assert power(0.001) == pytest.approx(1)
    assert power(1e9) == pytest.approx(0.05)
    assert power(0.1) > power(0.2) > power(0.5)


def test_cohorts_match_theory_and_replay():
    row = simulate(0.19, 383)
    assert json.loads(json.dumps(row, allow_nan=False)) == simulate(0.19, 383)
    assert row["null"] != simulate(0.19, 384)["null"]
    assert row["threshold"] == pytest.approx(
        NormalDist(0, 0.19 * math.sqrt(1.25)).inv_cdf(0.95)
    )
    for key, expected in [("null", 0.05), ("alternative", row["power"])]:
        cohort = row[key]
        assert cohort["trials"] == 20000
        assert cohort["rate"] == cohort["detections"] / cohort["trials"]
        assert cohort["rate"] == pytest.approx(expected, abs=0.015)
        low, high = cohort["wilson95"]
        assert 0 <= low < cohort["rate"] < high <= 1


def test_cli_replayable_grid(monkeypatch, capsys):
    grid = (0.001, 0.2)
    monkeypatch.setitem(sys.modules, "problems.discovery", SimpleNamespace(NOISE=grid))
    monkeypatch.setattr(sys, "argv", ["power", "--seed", "87", "--trials", "100"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["seed"] == 87
    assert len({row["seed"] for row in report["rows"]}) == len(grid)
    for sigma, row in zip(grid, report["rows"], strict=True):
        assert row == simulate(sigma, row["seed"], 100)
    assert report["rows"][0]["alternative"]["wilson95"][1] == 1


@pytest.mark.parametrize("sigma", [0, -1, math.nan, math.inf])
def test_invalid_noise(sigma):
    with pytest.raises(ValueError):
        power(sigma)
    with pytest.raises(ValueError):
        simulate(sigma, 1)


@pytest.mark.parametrize("n", [0, -3, 1.5, True])
def test_invalid_trials(n):
    with pytest.raises(ValueError):
        simulate(0.1, 1, n)
