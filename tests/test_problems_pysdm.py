"""Checks of the public references using only the base environment."""

import json
import re
from math import exp, expm1, isfinite, pi, sqrt

import pytest

from problems import pysdm


def test_catalogue():
    assert len(pysdm.TITLES) == len(set(pysdm.TITLES)) == len(pysdm.KERNELS) == 10
    assert len({pysdm.build(i, 0)[0] for i in range(10)}) == 10
    for kernels in pysdm.KERNELS:
        assert kernels and all(name.isidentifier() for name in kernels)
        assert len(kernels) == len(set(kernels))
    for index in (-1, 10):
        with pytest.raises(IndexError):
            pysdm.build(index, 0)
        with pytest.raises(IndexError):
            pysdm.native(index, {})


@pytest.mark.parametrize("index", range(10))
def test_seeded_contract(index):
    case = pysdm.build(index, 23)
    assert case == pysdm.build(index, 23)
    prompt, inputs, expected = case
    assert json.loads(json.dumps(case, allow_nan=False)) == list(case)
    other_prompt, other_inputs, other_expected = pysdm.build(index, 24)
    assert prompt == other_prompt
    public = json.dumps(
        [pysdm.TITLES[index], prompt, inputs, list(expected)], ensure_ascii=False
    ).lower()
    for package in ("pysdm", "pyrcel", "pypartmc", "particula"):
        assert package not in public
    assert not re.search(
        r"µm|μm|\bnm\b|cm[³⁻]|°c|percent|per mil|[%‰]|_(nm|um2?|cm3|g_m[23]|c|pct|pp)\b",
        public,
    )
    assert all(key in prompt for key in inputs)
    assert inputs != other_inputs and expected != other_expected
    assert len(expected) >= 2
    assert all(key in prompt for key in expected)
    assert all(
        isinstance(value, float) and isfinite(value) for value in expected.values()
    )


@pytest.fixture(params=(0, 13, 175, 2049))
def seed(request):
    return request.param


def test_full_kohler_curve(seed):
    _, x, y = pysdm.build(0, seed)
    dry = x["dry_m"]
    assert 24e-9 <= dry <= 55e-9
    kelvin_m = 2 * 0.072 / (1000 * 461.523055858115 * x["T_K"])

    def rh(radius):
        liquid = radius**3 - dry**3
        activity = liquid / (liquid + y["kappa"] * dry**3)
        return activity * exp(kelvin_m / radius)

    assert rh(x["growth"] * dry) == pytest.approx(x["RH"])
    critical = y["critical_m"]
    assert rh(critical) - 1 == pytest.approx(y["supersaturation"])
    assert rh(critical) > max(rh(critical * f) for f in (0.999, 1.001))
    assert y["leading_bias_fraction"] < 0
    leading = sqrt(3 * y["kappa"] * dry**3 / kelvin_m)
    assert leading / critical - 1 == pytest.approx(y["leading_bias_fraction"])


def _midpoint_integral(function, a, b, steps=2048):
    width = (b - a) / steps
    return width * sum(function(a + (i + 0.5) * width) for i in range(steps))


def test_accommodation_slows_smaller_drops_more(seed):
    _, x, y = pysdm.build(1, seed)
    initial = (x["r1_m"] ** 2 - x["r0_m"] ** 2) / x["observed_s"]
    later = (x["r2_m"] ** 2 - x["r1_m"] ** 2) / y["next_s"]
    assert 0 < initial < later
    assert 0 < y["MAC"] < 1 and y["delay_fraction"] > 0
    rv_t = 461.523055858115 * 283.15
    heat = 1000 * 2.48e6 / (0.025 * 283.15) * (2.48e6 / rv_t - 1)

    def inverse_speed(r, continuum=False):
        kn = 0 if continuum else 2.4e-5 / (r * sqrt(2 * rv_t))
        b = 4 / (3 * y["MAC"])
        d = 2.4e-5 * (1 + kn) / (1 + (b + 0.377) * kn + b * kn**2)
        return r * (heat + 1000 * rv_t / (d * 1228)) / x["excess"]

    r0, r1, r2 = x["r0_m"], x["r1_m"], x["r2_m"]
    assert 1e-6 <= r0 < r1 < r2 <= 9e-6
    assert _midpoint_integral(inverse_speed, r0, r1) == pytest.approx(x["observed_s"])
    assert _midpoint_integral(inverse_speed, r1, r2) == pytest.approx(y["next_s"])
    continuum = _midpoint_integral(lambda r: inverse_speed(r, True), r1, r2)
    assert y["next_s"] / continuum - 1 == pytest.approx(y["delay_fraction"])


def test_fallout_crossing_limits(seed):
    _, x, y = pysdm.build(2, seed)
    r = x["radii_m"]
    speeds = [1.19e8 * r[0] ** 2, 8000 * r[1], 8000 * r[2], 201 * r[3] ** 0.5]
    distances = [(v - y["updraft_m_s"]) * x["time_s"] for v in speeds]
    assert distances[0] < 0 < distances[1] < distances[2] < x["depth_m"] < distances[3]
    assert 0 < y["number_loss"] < x["mass_loss"] < 1
    assert y["enrichment"] * y["number_loss"] == pytest.approx(x["mass_loss"])
    fallen = [max(0, min(1, d / x["depth_m"])) for d in distances]
    counts = x["counts_m3"]
    masses = [n * radius**3 for n, radius in zip(counts, r)]
    for weights, loss in ((counts, y["number_loss"]), (masses, x["mass_loss"])):
        assert sum(w * f for w, f in zip(weights, fallen)) / sum(
            weights
        ) == pytest.approx(loss)


def test_coalescence_supply_volume_and_area(seed):
    _, x, y = pysdm.build(3, seed)
    a, b = x["a_m"], x["b_m"]
    na, nb, events = x["na_m3"], x["nb_m3"], y["events_m3"]
    assert 0 < events < min(na, nb)
    assert 10e-6 <= a < b <= 85e-6
    kernel = y["efficiency"] * pi * (a + b) ** 2 * abs(1.19e8 * a**2 - 8000 * b)
    assert na * nb * kernel * x["dt_s"] == pytest.approx(events)
    merged = (a**3 + b**3) ** (1 / 3)
    area = (na - events) * a**2 + (nb - events) * b**2 + events * merged**2
    assert 1 - area / (na * a**2 + nb * b**2) == pytest.approx(x["area_loss"])
    assert area * y["reff_m"] == pytest.approx(na * a**3 + nb * b**3, rel=1e-12, abs=0)


def test_conditional_freezing_and_area_bias(seed):
    _, x, y = pysdm.build(4, seed)
    cold = x["warm_frozen"] + (1 - x["warm_frozen"]) * y["conditional"]
    assert 0 < y["conditional"] < cold < 1
    assert 244.15 <= x["cold_K"] < x["warm_K"] <= 252.15
    assert 2e-12 <= x["small_m2"] < x["large_m2"] <= 90e-12
    for t, frozen in ((x["warm_K"], x["warm_frozen"]), (x["cold_K"], cold)):
        sites = exp(8.934 - 0.517 * (t - 273.15))
        small, large = (-expm1(-sites * x[key]) for key in ("small_m2", "large_m2"))
        assert small + y["large_share"] * (large - small) == pytest.approx(frozen)
    mean = x["small_m2"] + y["large_share"] * (x["large_m2"] - x["small_m2"])
    proxy = 1 - exp(-mean * exp(8.934 - 0.517 * (x["cold_K"] - 273.15)))
    assert cold < proxy
    assert proxy - cold == pytest.approx(y["mean_bias_fraction"])


def test_poisson_volume_scaling(seed):
    _, x, y = pysdm.build(5, seed)

    def rate(d):
        return 10 ** (-900.7 + 8502 * d - 26924 * d**2 + 29180 * d**3)

    dose = rate(x["daw1"]) * x["first_s"] + rate(x["daw2"]) * y["second_s"]
    assert 5e-6 <= x["small_m"] < x["large_m"] <= 15e-6
    small_volume = 4 * pi / 3 * x["small_m"] ** 3
    assert -expm1(-dose * small_volume) == pytest.approx(x["small_frozen"])
    large_frozen = 1 - (1 - x["small_frozen"]) ** ((x["large_m"] / x["small_m"]) ** 3)
    assert x["small_frozen"] < y["frozen_number"] < y["frozen_mass"] < large_frozen
    assert y["frozen_number"] == pytest.approx(
        x["small_frozen"] + x["large_share"] * (large_frozen - x["small_frozen"])
    )
    small_mass = (1 - x["large_share"]) * x["small_m"] ** 3
    large_mass = x["large_share"] * x["large_m"] ** 3
    assert y["frozen_mass"] == pytest.approx(
        (small_mass * x["small_frozen"] + large_mass * large_frozen)
        / (small_mass + large_mass)
    )


def test_optical_retrieval_bias_and_brightening(seed):
    _, x, y = pysdm.build(6, seed)
    assert -1 < y["uniform_bias_fraction"] < 0
    assert 0 < x["observed"] < x["observed"] + y["albedo_gain"] < 1

    def albedo(path, number):
        count = number * x["depth_m"]
        radius = (3 * path / (4 * pi * 1000 * count)) ** (1 / 3)
        tau = 3 * path / (2 * 1000 * radius)
        return 0.15 * tau / (2 + 0.15 * tau)

    path = y["path_kg_m2"]
    a, b, w = x["clean_m3"], x["polluted_m3"], x["polluted_share"]
    assert 25e6 <= a < b <= 450e6
    for scale, gain in ((1, 0), (2, y["albedo_gain"])):
        mean = (1 - w) * albedo(path, scale * a) + w * albedo(path, scale * b)
        assert mean == pytest.approx(x["observed"] + gain)
    uniform = path * (1 + y["uniform_bias_fraction"])
    assert albedo(uniform, (1 - w) * a + w * b) == pytest.approx(x["observed"])


def test_trace_isotope_inventory(seed):
    _, x, y = pysdm.build(7, seed)
    f = x["remaining"]
    assert -0.020 <= x["d18O"] <= -0.008
    assert -0.130 <= x["d2H"] <= -0.065
    assert f < y["after_warm"] < 1
    assert y["final_d2H"] < x["d2H"] < y["pooled_d2H"]
    assert f * y["final_d2H"] + (1 - f) * y["pooled_d2H"] == pytest.approx(x["d2H"])
    split = y["after_warm"]
    for initial, final, a, b, c in (
        (x["d18O"], x["final_d18O"], 1137, -0.4156, -0.0020667),
        (x["d2H"], y["final_d2H"], 24844, -76.248, 0.052612),
    ):
        ratio = 1 + initial
        for t, retained in ((x["warm_K"], split), (x["cool_K"], f / split)):
            ratio *= retained ** (exp(a / t**2 + b / t + c) - 1)
        assert ratio - 1 == pytest.approx(final)


def test_condensate_path_closure(seed):
    _, x, y = pysdm.build(8, seed)
    assert 6e-5 <= x["base_kg_m3"] < x["top_kg_m3"] <= 3.5e-4
    total = (x["base_kg_m3"] + x["top_kg_m3"]) * x["depth_m"] / 2
    assert y["liquid_kg_m2"] + y["ice_kg_m2"] == pytest.approx(total)
    assert 0 < y["bulk_fraction"] < 1
    assert y["liquid_kg_m2"] / total == pytest.approx(y["bulk_fraction"])

    def liquid_fraction(t):
        return min(1, max(0, (t - 245) / 25)) ** y["exponent"]

    def density(z):
        s = z / x["depth_m"]
        t = (1 - s) * x["base_K"] + s * x["top_K"]
        return liquid_fraction(t) * ((1 - s) * x["base_kg_m3"] + s * x["top_kg_m3"])

    assert liquid_fraction(x["probe_K"]) == pytest.approx(x["observed"])
    assert _midpoint_integral(density, 0, x["depth_m"]) == pytest.approx(
        y["liquid_kg_m2"]
    )


def test_constant_mixing_ratio_at_saturation(seed):
    _, x, y = pysdm.build(9, seed)

    def saturation(t):
        return 611.2 * exp(17.67 * (t - 273.15) / (t - 273.15 + 243.5))

    ratio = y["pressure_Pa"] / x["p_Pa"]
    crossing = x["T_K"] * ratio ** (287.0421396862956 / 1005)
    assert x["RH"] * saturation(x["T_K"]) * ratio == pytest.approx(saturation(crossing))
    assert 0 < ratio < 1
    assert 0 < y["height_m"] + y["dry_bias_m"] < y["height_m"]
    dry_height = (x["T_K"] - crossing) * 1005 / 9.80665
    assert dry_height == pytest.approx(y["height_m"] + y["dry_bias_m"])
    vapour_share = saturation(crossing) / y["pressure_Pa"]
    density_ratio = (
        1 - vapour_share + vapour_share * 287.0421396862956 / 461.523055858115
    )
    assert dry_height / density_ratio == pytest.approx(y["height_m"])
