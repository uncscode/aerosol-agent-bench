"""Public checks for the independent references. No pyrcel overlay required."""

import itertools
import json
import math
import re
from statistics import NormalDist

import pytest

from problems import pyrcel


def test_catalog():
    assert len(pyrcel.TITLES) == len(set(pyrcel.TITLES)) == len(pyrcel.KERNELS) == 10
    for kernels in pyrcel.KERNELS:
        assert kernels and all(name.isidentifier() for name in kernels)
    for index in [-1, 10]:
        with pytest.raises(IndexError):
            pyrcel.build(index, 0)
        with pytest.raises(IndexError):
            pyrcel.native(index, {})


@pytest.mark.parametrize("index", range(10))
def test_public_generation(index):
    prompt, inputs, expected = pyrcel.build(index, 7)
    assert pyrcel.build(index, 7) == (prompt, inputs, expected)
    other_prompt, other_inputs, other_expected = pyrcel.build(index, 8)
    assert prompt == other_prompt
    assert inputs != other_inputs and expected != other_expected
    public = json.dumps(
        [pyrcel.TITLES[index], prompt, inputs, list(expected)], ensure_ascii=False
    ).lower()
    assert not re.search(r"\b(pyrcel|pysdm|pypartmc|particula)\b", public)
    assert not re.search(
        r"\b(parcel_ode_sys|seq_approx|lognormal_activation|binned_activation|"
        r"arg2000|multimodelognorm|aerosolspecies|ka_cont|dv_cont)\b",
        public,
    )
    assert not re.search(
        r"_(?:nm|um|cm3|mg|g|fg)(?:_|\b)|\b(?:nm|um|cm|micrometers?|nanometers?)\b"
        r"|[%µμ]|percent",
        public,
    )
    payload = [prompt, inputs, expected]
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload
    assert len(expected) >= 2
    for key, value in inputs.items():
        values = value if isinstance(value, list) else [value]
        if key in ("S", "S_initial", "S_max", "test_S"):
            assert all(0 < abs(s) < 0.05 for s in values)
        if key == "N_m3":
            assert all(20e6 <= n <= 900e6 for n in values)
        if key.endswith("_m"):
            assert all(8e-9 <= r <= 6e-6 for r in values)
    for key, value in expected.items():
        assert key in prompt and type(value) is float and math.isfinite(value)


@pytest.mark.parametrize("seed", [0, 42, 2026])
def test_mixing_water_and_energy_closure(seed):
    _, d, y = pyrcel.build(0, seed)
    x = d["warm_fraction"]
    mixed = (1 - x) * d["cold_K"] + x * d["warm_K"]

    def vapor(t, rh):
        c = t - 273.15
        e = rh * 611.2 * math.exp(17.67 * c / (c + 243.5))
        return 0.622 * e / (d["P_Pa"] - e)

    water = (1 - x) * vapor(d["cold_K"], d["RH"]) + x * vapor(d["warm_K"], d["RH"])
    liquid = y["liquid_kg_kg"]
    assert 0 < liquid < water - vapor(mixed, 1)
    assert vapor(mixed, 1 + y["S_mix"]) == pytest.approx(water)
    assert vapor(y["final_K"], 1) + liquid == pytest.approx(water)
    assert 1004 * (y["final_K"] - mixed) == pytest.approx(2.25e6 * liquid)


@pytest.mark.parametrize("seed", [0, 42, 2026])
def test_haze_branches_and_water_mass(seed):
    _, d, y = pyrcel.build(1, seed)
    t = d["T_K"]
    a = 2 * 0.018 * (0.0761 - 1.55e-4 * (t - 273.15)) / (1000 * 8.314 * t)

    def drive(r):
        water = r**3 - d["dry_m"] ** 3
        activity = water / (water + d["kappa"] * d["dry_m"] ** 3)
        return 1 + d["S"] - activity * math.exp(a / r)

    low, high = y["stable_m"], y["unstable_m"]
    assert 18e-9 <= d["dry_m"] <= 35e-9
    assert d["dry_m"] < low < high < 2e-6
    assert abs(drive(low)) < 1e-12 and abs(drive(high)) < 1e-12
    assert drive(low * 1.01) < 0 < drive(high * 1.01)
    assert y["water_kg"] == pytest.approx(
        4 * math.pi / 3 * (high**3 - low**3) * 1000, abs=0
    )


@pytest.mark.parametrize("seed", [0, 42, 2026])
def test_size_selection_and_transport(seed):
    _, d, y = pyrcel.build(2, seed)
    assert d["mass_pass"] < y["passed_m3"] / sum(d["N_m3"]) < 1
    assert 0 < y["effective_m"] < y["cutoff_m"] < 5e-6
    _, d, y = pyrcel.build(3, seed)
    assert 4e-7 <= d["initial_m"] < d["final_m"] <= 3e-6
    assert y["growth_s"] > 0
    assert -1 < y["planar_bias"] < 0 and -1 < y["continuum_bias"] < 0
    # For planar growth, dt/dr is affine in radius, so a midpoint is exact.
    t, p, s = d["T_K"], d["P_Pa"], d["S"]
    r = 0.5 * (d["initial_m"] + d["final_m"])
    rd, rv = 8.314 / 0.0289, 8.314 / 0.018
    es = 611.2 * math.exp(17.67 * (t - 273.15) / (t - 29.65))
    rho = p / (rd * t * (1 + 0.61 * 0.622 * (1 + s) * es / p))
    diffusion = 2.11e-5 * (t / 273) ** 1.94 / (1.01325e-5 * p)
    conductivity = (4.39 + 0.071 * t) / 1000
    vapor = (
        rv * t / es * (r / diffusion + math.sqrt(2 * math.pi / (rv * t)) / d["accom"])
    )
    heat = (
        2.25e6
        / t
        * (2.25e6 / (rv * t) - 1)
        * (r / conductivity + math.sqrt(2 * math.pi / (rd * t)) / (0.96 * rho * 1004))
    )
    planar = 1000 * (vapor + heat) * (d["final_m"] - d["initial_m"]) / s
    assert y["growth_s"] * (1 + y["planar_bias"]) == pytest.approx(planar)


@pytest.mark.parametrize("seed", [0, 42, 2026])
def test_parcel_budget_and_crossing_times(seed):
    _, d, y = pyrcel.build(4, seed)
    assert -1e-4 < y["small_m_s"] < 0 < y["net_kg_kg_s"] < 1e-3
    assert d["dry_m"][0] < d["wet_m"][0] < 1e-6
    latent = 2.25e6 * y["net_kg_kg_s"]
    assert 1004 * y["dT_K_s"] + 9.81 * y["updraft_m_s"] == pytest.approx(latent)
    _, d, y = pyrcel.build(5, seed)
    assert d["S_initial"] < 0 < y["S_max"]
    assert 0 < y["positive_S_s"] < d["duration_s"]
    for sign in (-1, 1):
        time = (d["duration_s"] + sign * y["positive_S_s"]) / 2
        z = d["start_m_s"] * time * (1 - time / d["duration_s"])
        assert z == pytest.approx(y["onset_m"])


@pytest.mark.parametrize("seed", [0, 42, 2026])
def test_activation_and_competition(seed):
    _, d, y = pyrcel.build(6, seed)
    z0, z1 = (NormalDist().inv_cdf(n / d["N_m3"]) for n in d["active_m3"])
    assert math.log(d["S"][1] / d["S"][0]) == pytest.approx(
        1.5 * math.log(y["gsd"]) * (z1 - z0)
    )
    assert 0 < y["test_m3"] < d["N_m3"]
    # Invert the number tail to find the threshold dry radius at each S.
    for t, s, active in [
        *((d["T_K"], s, n) for s, n in zip(d["S"], d["active_m3"])),
        (d["test_K"], d["test_S"], y["test_m3"]),
    ]:
        a = 2 * (0.0761 - 0.000155 * (t - 273.15)) / (1000 * (8.314 / 0.018) * t)
        z = NormalDist().inv_cdf(1 - active / d["N_m3"])
        dry = d["median_m"] * y["gsd"] ** z
        critical = math.sqrt(3 * y["kappa"] * dry**3 / a)
        assert 2 * a / (3 * critical) == pytest.approx(s)
    _, d, y = pyrcel.build(7, seed)
    assert d["dry_m"][0] == 20e-9 and d["wet_m"][0] == 6e-8
    assert 0 < y["crossed_m3"] < y["window_m3"] < y["eq_m3"] < sum(d["N_m3"])
    _, d, y = pyrcel.build(8, seed)
    assert 0 < y["S_ratio"] < 1
    assert 0 < y["displaced_m3"] < d["N_m3"][0]
    assert 0 < y["gain_m3"] + y["displaced_m3"] <= d["N_m3"][1]


@pytest.mark.parametrize("seed", [0, 42, 2026])
def test_corrected_bin_moments(seed):
    _, d, y = pyrcel.build(9, seed)
    modes = list(zip(d["median_m"], d["gsd"], d["N_m3"]))
    lo, hi, bins = d["lower_m"], d["upper_m"], d["bins"]
    assert 8e-9 <= lo < hi <= 2.8e-7
    edges = [lo * (hi / lo) ** (j / bins) for j in range(bins + 1)]
    pdf = [
        sum(
            n * NormalDist(math.log(mu), math.log(g)).pdf(math.log(r)) / r
            for mu, g, n in modes
        )
        for r in edges
    ]
    for order in (0, 2, 3):
        exact = sum(
            n * mu**order * g ** (order**2 * math.log(g) / 2) for mu, g, n in modes
        )
        corrected = sum(
            y["count_factor"]
            * (b - a)
            * (pdf[i] + pdf[i + 1])
            / 2
            * (math.sqrt(a * b) * y["radius_factor"]) ** order
            for i, (a, b) in enumerate(itertools.pairwise(edges))
        )
        assert corrected / exact == pytest.approx(
            1 + (y["area_bias"] if order == 2 else 0)
        )
