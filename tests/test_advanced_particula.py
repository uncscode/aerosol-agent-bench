"""Replay the public observations and check the intervened physical states."""

import json
from copy import deepcopy
from math import exp, log, pi, prod, sqrt

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import entropy, norm

from problems import advanced_particula, particula


def case(index, seed):
    _, x, a = particula.build(index, seed)
    _, y, b = advanced_particula.extend(index, seed, x, a)
    return x, a, y, b


def approx(value):
    return pytest.approx(value, rel=1e-7, abs=1e-30)


@pytest.mark.parametrize("index", range(10))
def test_contract(index):
    _, x, a = particula.build(index, 17)
    original = deepcopy((x, a))
    q, y, b = advanced_particula.extend(index, 17, x, a)
    assert original == (x, a)
    assert (q, y, b) == advanced_particula.extend(index, 17, x, a)
    _, other_y, other_b = advanced_particula.extend(index, 18, x, a)
    assert y != other_y and b != other_b and b.keys() == other_b.keys()
    assert 3 <= len(b) <= 5 and b.keys().isdisjoint(a.keys() | x.keys() | y.keys())
    assert all(k in q and isinstance(v, float) for k, v in b.items())
    assert all(k in q for k in y)
    assert "particula" not in q.lower()
    json.dumps([q, y, b], allow_nan=False)


@pytest.fixture(params=[0, 63, 2**49 + 15])
def seed(request):
    return request.param


def test_collision_pair_counting(seed):
    x, a, y, b = case(0, seed)
    n = np.array(x["numbers_m3"])
    r = np.array(x["radii_m"])

    def events(counts, scale):
        # Re-evaluate the original kernels at arbitrary populations, including
        # pure modes. Recover diagonal event counts without the extension's algebra.
        args = iter(
            [
                x["temperature_K"],
                x["pressure_Pa"],
                x["density_kg_m3"],
                *(r * 1e6),
                *counts,
                scale * x["epsilon_m2_s3"],
            ]
        )
        return particula._collisions(lambda *_: next(args))[2]["events_m3_s"]

    def components(counts):
        total = events(counts, 1)
        shear = events(counts, 4) - total
        return total - shear, shear

    brown, shear = components(n)
    assert brown + shear == approx(a["events_m3_s"])
    design = np.column_stack([np.full(4, brown), shear * np.sqrt(y["epsilon_factors"])])
    residual = design @ [b["brown_stick"], b["shear_stick"]] - y["observed_m3_s"]
    assert np.linalg.norm(design.T @ residual) < 1e-10 * np.linalg.norm(design) ** 2
    assert 0 < b["brown_stick"] < 1 and 0 < b["shear_stick"] < 1

    def successful(counts):
        brown, shear = components(counts)
        return (
            brown * b["brown_stick"]
            + shear * sqrt(y["batch_factor"]) * b["shear_stick"]
        )

    factor = y["concentration_factor"]
    self1, self2 = successful([n[0], 0]), successful([0, n[1]])
    cross = successful(n) - self1 - self2
    initial = n * factor

    def rates(_, counts):
        left = initial - [2 * counts[0] + counts[2], 2 * counts[1] + counts[2]]
        i, j = left / n
        return [self1 * i * i, self2 * j * j, cross * i * j]

    counts = solve_ivp(
        rates, (0, y["batch_s"]), np.zeros(3), method="DOP853", rtol=1e-10, atol=1e-6
    ).y[:, -1]
    assert counts[2] == approx(b["cross_m3"])
    assert 1 - 2 * counts.sum() / initial.sum() == approx(b["parents_left"])
    assert 1 - (2 * counts[:2] + counts[2]) @ r**3 / (initial @ r**3) == approx(
        b["mass_left"]
    )


def test_resuspension(seed):
    x, a, y, b = case(1, seed)
    vent = a["flow_m3_s"] / prod(x["dimensions_m"])
    wall = vent * a["wall_fraction"] / (1 - a["survival"] - a["wall_fraction"])
    start = [a["survival"], a["wall_fraction"]]

    def advance(state, duration, flow):
        def rhs(_, state):
            air, surface = state
            net = air * wall - b["return_s_inv"] * surface
            return [-air * flow - net, net]

        return solve_ivp(rhs, (0, duration), state, rtol=1e-11, atol=1e-13).y[:, -1]

    air, surface = advance(start, y["chase_s"], vent)
    assert surface / air == approx(y["wall_air_ratio"])
    at_seal = advance(start, y["purge_s"], vent * y["purge_factor"])
    assert at_seal[0] == approx(b["air_at_seal"])
    final = advance(at_seal, y["sealed_s"], 0)
    assert final[0] == approx(b["air_final"])
    assert 1 - final.sum() == approx(b["vented_final"])


def test_activation_gate_and_volume(seed):
    x, a, y, b = case(2, seed)
    f = a["fraction_a"]
    ka, kb = x["kappa_a"], x["kappa_b"]
    share = b["external_share"]
    weights = np.array([1 - share, share * f, share * (1 - f)])
    sigma = log(x["geometric_sd"])

    def threshold(k, ss):
        def residual(d):
            def negative_ratio(g):
                return -exp(x["kelvin_diameter_m"] / (g * d)) / (1 + k / (g**3 - 1))

            peak = minimize_scalar(negative_ratio, bounds=(1, 100), method="bounded")
            return -peak.fun - 1 - ss

        return brentq(residual, 1e-9, 1e-6, xtol=1e-19)

    low = threshold(ka, x["supersaturation_fraction"])
    assert low < y["gate_m"] < a["cutoff_m"]
    z = lambda d: log(d / x["median_dry_m"]) / sigma
    assert weights[1] * (norm.cdf(z(y["gate_m"])) - norm.cdf(z(low))) == approx(
        y["gated_active"]
    )
    kappas = [f * ka + (1 - f) * kb, ka, kb]
    cuts = np.array([threshold(k, b["required_ss"]) for k in kappas])
    limits = np.log(cuts / y["new_median_m"]) / sigma
    assert weights @ norm.sf(limits) == approx(y["target_active"])
    volumes = weights * [
        quad(lambda z: exp(3 * sigma * z) * norm.pdf(z), c, 12)[0] for c in limits
    ]
    assert volumes.sum() / exp(4.5 * sigma**2) == approx(b["active_volume"])
    assert (f * volumes[0] + volumes[1]) / volumes.sum() == approx(b["active_a_share"])


def test_sweep_inventory(seed):
    x, a, y, b = case(3, seed)
    mass = np.multiply(x["numbers_m3"][1:], x["initial_kg_each"][1:]) + [
        a["fine_gain_kg_m3"],
        a["coarse_gain_kg_m3"],
    ]
    fine, coarse = b["fine_s_inv"], b["coarse_s_inv"]
    assert fine > coarse > 0
    for i, value in enumerate(y["remaining_kg_m3"], 1):
        assert mass @ np.exp(-i * y["interval_s"] * np.array([fine, coarse])) == approx(
            value
        )
    rates = np.multiply([fine, coarse], y["heat_factors"])
    stripped = np.array(
        [
            quad(lambda t, m=m, k=k: m * k * exp(-k * t), 0, b["stop_s"], epsabs=1e-25)[
                0
            ]
            for m, k in zip(mass, rates)
        ]
    )
    assert stripped.sum() == approx(mass.sum() * y["target_removed"])
    assert stripped[0] / stripped.sum() == approx(b["fine_vapor_share"])


def test_growth_allocation(seed):
    x, a, y, b = case(4, seed)
    grid = np.log(x["diameter_m"])

    def hazard(d):
        sink = exp(np.interp(log(d), grid, np.log(x["sink_s_inv"])))
        growth = exp(np.interp(log(d), grid, np.log(x["nominal_growth_m_s"])))
        return (sink + (d > b["onset_m"]) * b["extra_s_inv"]) / (
            growth * a["growth_multiplier"]
        )

    def integrate(start, stop):
        return quad(hazard, start, stop, points=[*x["diameter_m"], b["onset_m"]])[0]

    early, middle, last = [
        integrate(start, end)
        for start, end in [(1.6e-9, 4e-9), (4e-9, 7e-9), (7e-9, 12e-9)]
    ]
    entry = x["entry_flux_m3_s"]
    assert entry * exp(-early - middle) == approx(y["flux7_m3_s"])
    assert y["flux7_m3_s"] * exp(-last) == approx(y["flux12_m3_s"])
    w = y["early_weight"]
    first, second = b["before_factor"], b["after_factor"]
    assert w * first + (1 - w) * second == approx(y["budget"])
    assert early / (w * first**2) == approx((middle + last) / ((1 - w) * second**2))
    assert entry * exp(-early / first - (middle + last) / second) == approx(
        b["best_m3_s"]
    )


def test_fallout_uniform_height(seed):
    x, a, y, b = case(5, seed)
    sigma, mu = log(x["geometric_sd"]), x["viscosity_Pa_s"]

    def fraction(v, order):
        def residual(radius):
            re = 2 * radius * v * x["air_kg_m3"] / mu
            return 4 * pi / 3 * radius**3 * a[
                "density_kg_m3"
            ] * 9.80665 - 6 * pi * mu * radius * v * (1 + 0.15 * re**0.687)

        cutoff = brentq(residual, 1e-5, 1.5e-4, xtol=1e-18)

        def tail(r):
            return norm.sf(log(r / x["median_radius_m"]) / sigma - order * sigma)

        return (tail(cutoff) - tail(1.5e-4)) / (tail(1e-5) - tail(1.5e-4))

    speed, height = b["updraft_m_s"], b["launch_m"]
    for t, measured in zip(y["times_s"], y["sheet_fractions"]):
        assert fraction(speed + height / t, 3) == approx(measured)
    for order, key in [(0, "number_deposited"), (3, "mass_deposited")]:
        expected = (
            quad(
                lambda h, order=order: fraction(
                    speed * y["wind_factor"] + h / y["run_s"], order
                ),
                0,
                height,
            )[0]
            / height
        )
        assert b[key] == approx(expected)
    assert 0 < b["number_deposited"] < b["mass_deposited"] < 1


def test_etching_species_matrix(seed):
    x, a, y, b = case(6, seed)
    n, r = np.array(x["numbers_m3"]), np.array(x["radii_m"])
    area, core = n * r**2, n * r**3
    dose = x["coating_to_core_mass"] * core.sum()
    share = b["area_share"]
    coating = dose * (share * area / area.sum() + (1 - share) * core / core.sum())

    def diversity_and_index(shell):
        matrix = np.column_stack([np.diag(core), shell])
        bulk = exp(entropy(matrix.sum(axis=0)))
        local = np.average(entropy(matrix, axis=1), weights=matrix.sum(axis=1))
        return bulk, (exp(local) - 1) / (bulk - 1)

    assert diversity_and_index(coating) == approx(
        [a["bulk_diversity"], y["hybrid_index"]]
    )
    final_r = np.cbrt((core + coating) / n) - b["etch_m"]
    left = np.maximum(n * final_r**3 - core, 0)
    assert left.sum() == approx(y["retained"] * dose)
    assert left[-1] / coating[-1] == approx(b["coarse_retained"])
    assert diversity_and_index(left) == approx(
        [b["etched_diversity"], b["etched_index"]]
    )


def test_impactor_when_coarse_extinction_dominates():
    # Extreme channel errors used to drive the fitted bypass below zero.
    base = iter([60e-9, 245e-9, 1.45, 0.008, 2e9, 5e7])
    _, x, a = particula._optics(lambda *_: next(base))
    choose_upper = iter([True, False, True, False, False, False])
    _, y, b = advanced_particula._optics(
        lambda lo, hi: hi if next(choose_upper) else lo, x, a
    )
    assert 0 < b["bypass"] < 1
    assert x["radii_m"][0] < b["half_m"] < x["radii_m"][1]
    assert all(v > 0 for v in y["filtered_m_inv"])


def test_impactor_fit_and_closure(seed):
    x, a, y, b = case(7, seed)
    n = np.array([a["fine_m3"], a["coarse_m3"]])
    r = np.array(x["radii_m"])
    m = complex(x["index_real"], x["index_imag"])
    spectra = np.array(
        [
            [particula._sphere(size, wave, m) for size in r]
            for wave in x["wavelengths_m"]
        ]
    )
    design = spectra[:, :, 0] * n
    assert 0 < b["bypass"] < 1 and r[0] < b["half_m"] < r[1]
    passed = 1 - (1 - b["bypass"]) / (1 + (b["half_m"] / r) ** 2)
    residual = design @ passed - y["filtered_m_inv"]
    assert np.linalg.norm(design.T @ residual) < 1e-10 * np.linalg.norm(design) ** 2
    final = n * passed / (1 + (r / (b["half_m"] * y["cut_factor"])) ** 2)
    ext, sca = final @ spectra[-1]
    assert sca + b["absorb_m_inv"] == approx(ext)
    assert ext * b["final_albedo"] == approx(sca)
    assert final @ r**3 == approx(b["volume_left"] * (n @ r**3))


def test_two_temperature_closure(seed):
    x, a, y, b = case(8, seed)
    rho, n = x["density_kg_m3"], x["number_m3"]
    remaining = x["volatile_kg_m3"] - a["gas_kg_m3"] * y["scrubbed"]
    mv, mc = x["vapor_kg_mol"], x["core_kg_mol"]
    gas_constant = 8.31446261815324

    def gas(t, radius, count):
        core = 4 * pi * x["dry_radius_m"] ** 3 * rho * count / 3
        liquid = 4 * pi * radius**3 * rho * count / 3 - core
        vapor = remaining - liquid
        mole_fraction = (liquid / mv) / (liquid / mv + core / mc)
        p = vapor / mv * gas_constant * t
        pure = (
            p
            / mole_fraction
            * exp(-2 * x["tension_N_m"] * mv / (rho * gas_constant * t * radius))
        )
        assert log(pure / x["pure_pressure_Pa"]) == approx(
            b["latent_J_mol"] / gas_constant * (1 / x["temperature_K"] - 1 / t)
        )
        return vapor

    hot = gas(y["hot_K"], y["observed_m"], n)
    cold = gas(y["cold_K"], b["cold_m"], n * y["seed_factor"])
    assert cold == approx(b["cold_kg_m3"])
    assert b["heat_J_m3"] == approx((hot - cold) * b["latent_J_mol"] / mv)


def test_capture_with_intermediate_neutralization(seed):
    x, a, y, b = case(9, seed)
    strength = (
        12
        * (1.602176634e-19) ** 2
        / (
            4
            * pi
            * 8.8541878188e-12
            * 1.000530569
            * (x["particle_radius_m"] + x["collector_radius_m"])
            * 1.380649e-23
            * x["temperature_K"]
        )
    )
    positive, negative = a["positive_fraction"], a["negative_fraction"]
    weights = np.array([positive, 1 - positive - negative, negative])
    rates = np.array([exp(-strength), 1, 1 + strength])
    stage1 = weights * np.exp(-rates * b["plus_dose"])
    original = stage1 * np.exp(-rates[::-1] * b["minus_dose"])
    assert original.sum() == approx(y["pair_survival"])
    assert original[0] / original[2] == approx(y["outlet_ratio"])
    q = y["neutralized"]
    feed = np.array([[1 - q, 0, 0], [q, 1, q], [0, 0, 1 - q]]) @ stage1
    removed = feed * -np.expm1(-rates[::-1] * b["minus_dose"] * y["dose_factor"])
    assert removed.sum() + b["new_survival"] == approx(stage1.sum())
    assert removed[0] == approx(b["positive_caught"] * removed.sum())
    assert feed[1] - removed[1] == approx(b["neutral_out"] * b["new_survival"])
