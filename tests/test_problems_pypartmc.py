"""Public problem-generation and physical checks without the peer overlay."""

import json
import math
import re
import sys

import pytest

from problems import pypartmc as bank


def test_bank_contract(monkeypatch):
    monkeypatch.setitem(sys.modules, "PyPartMC", None)
    assert len(bank.TITLES) == len(set(bank.TITLES)) == len(bank.KERNELS) == 10
    for index, kernels in enumerate(bank.KERNELS):
        assert kernels and all(re.fullmatch(r"[A-Z]\w*\.\w+", k) for k in kernels)
        case = bank.build(index, 314)
        assert case == bank.build(index, 314)
        prompt, inputs, expected = case
        assert not re.search(r"partmc|particula|pyrcel|pysdm", prompt, re.IGNORECASE)
        assert not re.search(
            r"(?<![a-z])(?:nm|fg|ppb|pct)\b|percent|%",
            " ".join((prompt, *inputs, *expected)),
            re.IGNORECASE,
        )
        assert len(expected) >= 2
        assert all(label in prompt for label in expected)
        assert all(isinstance(v, float) and math.isfinite(v) for v in expected.values())
        assert json.loads(json.dumps(case, allow_nan=False)) == list(case)
        _, other, values = bank.build(index, 315)
        assert inputs != other and expected != values
    for index in (-1, 10):
        with pytest.raises(IndexError):
            bank.build(index, 1)


def _volume(d_m):
    return math.pi / 6 * d_m**3


@pytest.mark.parametrize("seed", [0, 12, 1001])
def test_volume_and_composition(seed):
    _, x, y = bank.build(0, seed)
    assert 80e-9 <= x["dry_m"] <= 180e-9
    bc, salt = x["bc_fraction"], y["salt_fraction"]
    specific_volume = bc / 1800 + salt / 1770 + (1 - bc - salt) / 1250
    assert math.isclose(x["dry_kg"] * specific_volume, _volume(x["dry_m"]))
    assert math.isclose(
        y["density_kg_m3"] * _volume(x["wet_m"]), x["dry_kg"] + y["water_kg"]
    )
    _, x, y = bank.build(1, seed)
    assert x["cut_m"] == 129e-9
    assert all(58e-9 <= d <= 157e-9 for d in x["diameter_m"])
    assert math.isclose(y["triple_m"] ** 3, sum(d**3 for d in x["diameter_m"][:3]))
    assert 0 < y["area_loss"] < 1 and 0 < y["large_bc_share"] < 1

    _, x, y = bank.build(2, seed)
    assert all(1e-19 <= m <= 9e-18 for row in x["masses_kg"] for m in row)
    assert 1 < y["alpha"] < y["gamma"] <= 3
    assert 0 < y["grouped_chi"] < 1
    assert math.isclose(y["alpha"] - 1, y["chi"] * (y["gamma"] - 1))
    _, x, y = bank.build(3, seed)
    assert all(50e-9 <= d < 100e-9 for d in x["diameter_m"][:3])
    assert all(100e-9 <= d < 200e-9 for d in x["diameter_m"][3:])
    volumes = [_volume(d) for d in x["diameter_m"][:3]]
    old = sum(f * v * 1800 for f, v in zip(x["bc_volume_fraction"][:3], volumes))
    assert math.isclose(y["small_bc_kg"] / volumes[0] * sum(volumes), old)
    assert 0 < y["chi"] < 1 and y["moved_kg"] > 0


def _saturation(x, dry, wet):
    k = 0.1 + 0.51 * x["salt_volume_fraction"]
    water = wet**3 - dry**3
    kelvin_m = 4 * 0.073 * 0.018 / (1000 * 8.314472 * x["temp_K"])
    return water * math.exp(kelvin_m / wet) / (water + k * dry**3)


@pytest.mark.parametrize("seed", [3, 29, 333])
def test_equilibrium_and_critical_point(seed):
    _, x, y = bank.build(4, seed)
    dry, wet = x["dry_m"], y["wet_m"]
    assert math.isclose(_saturation(x, dry, wet), x["rh_high"])
    low = math.cbrt(wet**3 - 6 * y["gain_kg"] / (1000 * math.pi))
    assert math.isclose(_saturation(x, dry, low), x["rh_low"])
    assert 0 < y["kelvin_ratio"] < 1

    _, x, y = bank.build(5, seed)
    assert 0.0014 <= x["supersaturation"] <= 0.0055
    assert 70e-9 <= x["median_m"] <= 110e-9
    dry, wet = y["threshold_m"], y["critical_m"]
    peak = _saturation(x, dry, wet)
    assert math.isclose(peak - 1, x["supersaturation"])
    assert _saturation(x, dry, wet * 0.99) < peak
    assert _saturation(x, dry, wet * 1.01) < peak
    assert (dry < x["median_m"]) == (y["active_fraction"] > 0.5)


@pytest.mark.parametrize("seed", [1, 56, 850])
def test_modal_measurements(seed):
    from statistics import NormalDist

    _, x, y = bank.build(6, seed)
    models = [
        (n, NormalDist(math.log2(m), math.log2(s)))
        for m, s, n in zip(x["medians_m"], x["gsd"], [y["first_m3"], y["second_m3"]])
    ]
    for lower, channel in zip((25e-9, 100e-9), x["channels_m3"]):
        density = sum(
            n * dist.pdf(math.log2(lower) + 0.25 + 0.5 * i)
            for i in range(4)
            for n, dist in models
        )
        assert math.isclose(0.5 * density, channel)
    _, x, y = bank.build(7, seed)
    bc = x["bc_mass_fraction"]
    full_volume = x["number_m3"] * _volume(
        x["median_m"] * x["gsd"] ** (1.5 * math.log(x["gsd"]))
    )
    sectional_volume = y["bc_kg_m3"] * (1 / 1800 + (1 / bc - 1) / 1250)
    assert math.isclose(
        sectional_volume / full_volume,
        y["captured_fraction"] * (1 + y["quadrature_error"]),
    )


@pytest.mark.parametrize("seed", [2, 19, 899])
def test_gas_and_condensate_budgets(seed):
    _, x, y = bank.build(8, seed)
    assert all(0 < v <= 50e-9 for v in x["source_mol_mol"] + x["background_mol_mol"])
    air = x["pressure_Pa"] / (8.314472 * x["temp_K"])
    f = y["source_fraction"]
    no2, so2 = [
        f * a + (1 - f) * b
        for a, b in zip(x["source_mol_mol"], x["background_mol_mol"])
    ]
    assert math.isclose(no2 * air, x["tracer_mol_m3"])
    assert math.isclose((y["so2_mol_mol"] - so2) * air, x["pulse_mol_m3"])
    assert math.isclose(
        y["column_molecules_m2"] / x["height_m"], y["so2_mol_mol"] * air * 6.02214179e23
    )

    _, x, y = bank.build(9, seed)
    assert all(40e-9 <= d <= 195e-9 for d in x["diameter_m"])
    dv = _volume(y["small_m"]) - _volume(x["diameter_m"][0])
    assert math.isclose(dv * x["number_m3"][0] * 1250, y["small_oc_kg_m3"])
    assert 0 < y["small_oc_kg_m3"] < sum(x["doses_kg_m3"])
    assert y["split_ratio"] > 1
