"""Independent inverse, conservation and quadrature checks on synthetic public seeds."""

from copy import deepcopy
from math import exp, isclose, log, pi, sqrt

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.optimize import root
from scipy.special import entr, ndtr, ndtri

from problems import pypartmc
from problems.advanced_pypartmc import extend


@pytest.fixture(params=[0, 37, 2**49 + 11])
def case(request):
    def generate(index):
        seed = request.param
        _, x, y = pypartmc.build(index, seed)
        original = deepcopy((x, y))
        prompt, observed, result = extend(index, seed, x, y)
        assert (x, y) == original
        assert extend(index, seed, x, y) == (prompt, observed, result)
        assert 3 <= len(result) <= 5
        assert all(key in prompt for key in observed.keys() | result.keys())
        assert not (result.keys() & (observed.keys() | y.keys()))
        assert all(isinstance(v, float) and np.isfinite(v) for v in result.values())
        return x, y, observed, result

    return generate


def test_recoat_mass_balance(case):
    x, y, f, a = case(0)
    bc = x["bc_fraction"] * x["dry_kg"]
    salt = y["salt_fraction"] * x["dry_kg"]
    oc = x["dry_kg"] - bc - salt

    def water(org, sulfate, rh):
        return 1000 * (0.10 * org / 1250 + 0.61 * sulfate / 1770) / (1 / rh - 1)

    assert isclose(water(oc, salt, a["ambient_rh"]), y["water_kg"])
    oc *= 1 - a["oc_loss"]
    assert isclose(bc + oc + salt + water(oc, salt, a["ambient_rh"]), f["recovered_kg"])
    salt += a["coating_kg"]
    liquid = water(oc, salt, f["next_rh"])
    volume = bc / 1800 + oc / 1250 + salt / 1770 + liquid / 1000
    assert isclose(volume, pi * x["wet_m"] ** 3 / 6)
    assert isclose(a["restored_kg_m3"] * volume, bc + oc + salt + liquid)


def test_separator_inverse(case):
    x, y, f, a = case(1)
    volumes = np.array(x["diameter_m"]) ** 3
    d = np.cbrt(np.add.reduceat(volumes, [0, 3, 5]))
    bc = np.add.reduceat(volumes * x["bc_volume_fraction"], [0, 3, 5])
    design = np.column_stack((x["cut_m"] / d, (d / x["cut_m"]) ** 2))

    def errors(hazards):
        transmitted = np.exp(-design @ hazards)
        return [
            transmitted.mean() - f["number_pass"],
            np.average(transmitted, weights=d**2) - f["area_pass"],
        ]

    fit = root(errors, [0.4, 0.4])
    assert fit.success
    np.testing.assert_allclose(fit.x, [a["diffusion_hazard"], a["impact_hazard"]])
    factor = f["flow_factor"]
    passed = np.exp(-design @ (fit.x * [1 / factor, factor]))
    assert isclose(np.average(passed, weights=bc), a["bc_pass"])
    assert isclose(
        np.average(passed, weights=d**2) * (1 - y["area_loss"]), a["net_area"]
    )


def _mixing(mass, weights):
    total = mass.sum(axis=1)
    alpha = np.exp(
        np.average(entr(mass / total[:, None]).sum(axis=1), weights=weights * total)
    )
    bulk = weights @ mass
    gamma = np.exp(entr(bulk / bulk.sum()).sum())
    return alpha, gamma, (alpha - 1) / (gamma - 1)


def test_selective_scavenging(case):
    x, y, f, a = case(2)
    mass = np.array(x["masses_kg"])[:, :3]
    total = mass.sum(axis=1)
    uniform = np.outer(total / total.sum(), mass.sum(axis=0))
    aged = mass + a["exchange"] * (uniform - mass)
    alpha, gamma, _ = _mixing(aged, np.ones(len(mass)))
    assert isclose(gamma, y["gamma"])
    assert isclose(alpha, f["alpha_factor"] * y["alpha"])
    weights = np.exp(-a["exposure"] * aged[:, 2] / total)
    retention = (weights @ aged) / mass.sum(axis=0)
    assert isclose(retention[0], f["bc_target"])
    assert isclose(retention[2], a["salt_retained"])
    assert isclose(_mixing(aged, weights)[2], a["survivor_chi"])


def test_boundary_shift(case):
    x, y, f, a = case(3)
    d = np.array(x["diameter_m"])
    volume = pi * d**3 / 6
    initial = np.array(x["bc_volume_fraction"])
    lower = d < 100e-9
    center = np.average(initial[lower], weights=volume[lower])
    variance = np.average((initial[lower] - center) ** 2, weights=volume[lower])
    progress = 1 - sqrt(f["lower_variance"] / variance)
    moved = 900 * volume[lower] @ np.abs(initial[lower] - center)
    upper = (f["transfer_kg"] - progress * moved) / (y["moved_kg"] - moved)
    assert isclose(progress, a["lower_progress"])
    assert isclose(upper, a["upper_progress"])
    fractions = initial.copy()
    for boundary, duration in [(100e-9, 1), (130e-9, f["time_factor"])]:
        for mask, p in [(d < boundary, progress), (d >= boundary, upper)]:
            avg = np.average(fractions[mask], weights=volume[mask])
            fractions[mask] += (avg - fractions[mask]) * (1 - (1 - p) ** duration)
        assert isclose(volume @ fractions, volume @ initial)
    mass = np.column_stack((1800 * volume * fractions, 1250 * volume * (1 - fractions)))
    assert isclose(mass[3, 0], a["crossing_bc_kg"])
    assert isclose(_mixing(mass, np.ones(len(d)))[2], a["remapped_chi"])


def test_water_donors_and_equilibrium(case):
    x, y, f, a = case(4)
    vapor = f["saturation_kg_m3"]
    count = (f["dose_kg_m3"] - vapor * (x["rh_high"] - x["rh_low"])) / y["gain_kg"]
    assert isclose(count, a["seed_m3"])
    deposited = (a["added_wet_m"] ** 3 - f["added_m"] ** 3) * 1000 * pi / 6
    donated = deposited * f["added_ratio"] * a["donor_share"]
    assert isclose(
        vapor * (x["rh_high"] - a["box_rh"]),
        count * (deposited * f["added_ratio"] - donated),
    )
    old_wet = np.cbrt(y["wet_m"] ** 3 - donated * 6 / (1000 * pi))
    for dry, wet in [(x["dry_m"], old_wet), (f["added_m"], a["added_wet_m"])]:
        k = 0.1 + 0.51 * x["salt_volume_fraction"]
        kelvin = 4 * 0.073 * 0.018 / (1000 * 8.314472 * x["temp_K"] * wet)
        assert isclose(exp(kelvin) / (1 + k / ((wet / dry) ** 3 - 1)), a["box_rh"])


def test_threshold_distribution(case):
    x, y, f, a = case(5)
    sigma = log(x["gsd"])
    z = ndtri(f["number_active"])
    width = 3 * sigma**2 / (ndtri(f["mass_active"]) - z)
    assert isclose(sqrt(width**2 - sigma**2), a["log_scatter"])
    assert isclose(
        x["median_m"] * exp(-z * width) / y["threshold_m"], a["threshold_bias"]
    )

    # Integrate over thresholds instead of dry diameters.
    def selected(power):
        median = x["median_m"] * exp(power * sigma**2)
        cut = log(f["cut_m"] / median) / sigma
        center = log(y["threshold_m"] * a["threshold_bias"] / median) / sigma
        spread = a["log_scatter"] / sigma
        split = (cut - center) / spread
        tail, _ = quad(
            lambda q: ndtr(-center - spread * q) * exp(-q * q / 2), split, 14
        )
        return ndtr(split) + tail / sqrt(2 * pi) / ndtr(-cut)

    assert isclose(selected(0), a["selected_number"])
    assert isclose(selected(3), a["selected_mass"])


def test_evaporator_moments(case):
    x, y, f, a = case(6)
    counts = np.array([y["first_m3"], y["second_m3"]])
    widths = np.log(x["gsd"])

    def larger_than(d, time):
        initial = sqrt(d * d + time * a["rate_m2_s"])
        return counts @ ndtr(np.log(np.array(x["medians_m"]) / initial) / widths)

    assert isclose(larger_than(0, f["residence_s"]), f["survivors_m3"])
    t = f["short_s"]
    assert isclose(larger_than(0, t), (1 - a["vanished"]) * counts.sum())
    assert isclose(larger_than(70e-9, t) - larger_than(140e-9, t), a["band_m3"])
    # Tail integral of surviving number over particle volume.
    third, _ = quad(lambda u: 3 * exp(3 * u) * larger_than(1e-7 * exp(u), t), -15, 10)
    assert isclose(1250 * pi / 6 * 1e-21 * third, a["residue_kg_m3"], rel_tol=1e-7)


def test_missing_mode_quadrature(case):
    x, _, f, a = case(7)
    bc = x["bc_mass_fraction"]
    rho = 1 / (bc / 1800 + (1 - bc) / 1250)
    centers = np.log([x["median_m"], a["coarse_m"]])
    widths = np.log([x["gsd"], f["coarse_gsd"]])
    counts = np.array([x["number_m3"], a["coarse_m3"]])

    def moment(order, lo=1e-12, hi=1e-2):
        def integrand(u):
            z = (u - centers) / widths
            return (
                (counts @ (np.exp(-z * z / 2) / widths)) * exp(order * u) / sqrt(2 * pi)
            )

        return quad(integrand, log(lo), log(hi), epsabs=1e-30)[0]

    assert isclose(moment(2) * pi, f["surface_m2_m3"])
    assert isclose(moment(3) * pi * rho * bc / 6, f["total_bc_kg_m3"])
    assert isclose(moment(3, 25e-9, a["upper_m"]) / moment(3), f["coverage"])
    assert isclose(moment(0, a["upper_m"]) / counts.sum(), a["number_overflow"])


def test_sulfur_ode(case):
    x, y, f, a = case(8)
    air = x["pressure_Pa"] / (8.314472 * x["temp_K"])
    no2, so2 = np.array(x["background_mol_mol"]) * air
    initial = [x["tracer_mol_m3"], y["so2_mol_mol"] * air, 0, 0]

    def evolve(exchange):
        def rhs(_, state):
            tracer, gas, salt, _ = state
            loss = a["oxidation_s"] * gas
            return [
                exchange * (no2 - tracer),
                exchange * (so2 - gas) - loss,
                loss - exchange * salt,
                exchange * salt,
            ]

        return solve_ivp(rhs, [0, f["age_s"]], initial, atol=1e-20, rtol=1e-11).y[:, -1]

    observed = evolve(a["exchange_s"])
    assert isclose(observed[0], f["no2_obs"])
    assert isclose(observed[1], f["so2_obs"])
    _, gas, salt, exported = evolve(a["exchange_s"] * f["ventilation_factor"])
    assert isclose(gas, a["final_mol_m3"])
    assert isclose(salt * x["height_m"], a["retained_mol_m2"])
    assert isclose(exported * x["height_m"], a["exported_mol_m2"])


def test_capped_recession(case):
    x, _, f, a = case(9)
    count = np.array(x["number_m3"])
    cores = np.array(x["diameter_m"])
    conversion = 1250 * pi / 6 * count

    def diameter(oc):
        return np.cbrt(cores**3 + oc / conversion)

    def deposit(oc, dose):
        weights = count * diameter(oc) ** 2
        return oc + dose * weights / weights.sum()

    def erode(doses):
        mass = deposit(deposit(0, doses[0]), doses[1])
        remaining = np.maximum(cores, diameter(mass) - 2 * a["depth_m"])
        return conversion * (remaining**3 - cores**3)

    doses = x["doses_kg_m3"]
    measured = erode(doses)
    assert measured[0] == 0 < measured[2]
    assert isclose(measured.sum(), f["remaining_kg_m3"])
    stripped = erode(doses[::-1])
    assert isclose(stripped.sum() + a["stripped_kg_m3"], sum(doses))
    final = deposit(stripped, f["recovery"] * a["stripped_kg_m3"])
    assert isclose(diameter(final)[0], a["recycled_m"])
    assert isclose(final[2] / final.sum(), a["large_oc_share"])
