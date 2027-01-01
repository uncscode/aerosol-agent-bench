"""Independent inversions, forward trajectories and budget checks for droplet cases."""

import json
from copy import deepcopy
from itertools import combinations
from math import exp, pi, sqrt

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtri
from scipy.stats import gamma, lognorm

from problems import advanced_pysdm, pysdm


def case(index, seed):
    _, x, y = pysdm.build(index, seed)
    _, f, a = advanced_pysdm.extend(index, seed, x, y)
    return x, y, f, a


@pytest.fixture(params=[0, 67, 2**49 + 1])
def seed(request):
    return request.param


@pytest.mark.parametrize("index", range(10))
def test_extension_contract(index):
    _, x, y = pysdm.build(index, 9)
    original = deepcopy((x, y))
    result = advanced_pysdm.extend(index, 9, x, y)
    assert (x, y) == original
    assert advanced_pysdm.extend(index, 9, *original) == result
    question, fields, answers = result
    assert 3 <= len(answers) <= 5
    assert not (answers.keys() & (x.keys() | y.keys() | fields.keys()))
    assert all(name in question for name in (*fields, *answers))
    assert all(type(v) is float for v in answers.values())
    assert json.loads(json.dumps(result, allow_nan=False)) == list(result)
    _, _, other, changed = case(index, 10)
    assert fields != other and answers != changed


def test_scan_fit_and_volume_tail(seed):
    x, y, f, a = case(0, seed)
    kelvin = 0.144 / (1000 * 461.523055858115 * x["T_K"])

    def peak(core, coat=0):
        dry_volume = core**3 + coat**3
        solute = y["kappa"] * core**3 + f["coat_kappa"] * coat**3

        def objective(log_growth):
            volume = dry_volume * exp(3 * log_growth)
            water = volume - dry_volume
            return 1 - exp(kelvin / volume ** (1 / 3)) * water / (water + solute)

        return -minimize_scalar(objective, bounds=(0, 5), method="bounded").fun

    radii = [
        brentq(lambda r, level=level: peak(r) - level, 1e-9, 2e-7, xtol=1e-20)
        for level in f["scan_excess"]
    ]
    slope, offset = np.polyfit(np.log(radii), ndtri(f["active_fraction"]), 1)
    assert exp(-offset / slope) == pytest.approx(a["median_m"], rel=1e-8, abs=1e-30)
    assert -1 / slope == pytest.approx(a["log_sd"])
    assert peak(a["cutoff_m"], f["coat_m"]) == pytest.approx(f["test_excess"])
    # Integrate using the dimensionless core radius relative to the median.
    distribution = lognorm(a["log_sd"])
    limit = a["cutoff_m"] / a["median_m"]
    assert distribution.sf(limit) == pytest.approx(a["coated_active"])
    tail = quad(lambda r: r**3 * distribution.pdf(r), limit, np.inf)[0]
    assert tail / distribution.moment(3) == pytest.approx(a["core_volume"])


def test_closed_chamber_trajectory(seed):
    x, y, f, a = case(1, seed)
    rv_t = 461.523055858115 * 283.15
    b = 4 / (3 * y["MAC"])
    h = 1000 * 2.48e6 / (0.025 * 283.15) * (2.48e6 / rv_t - 1)

    def advance(state, dt, n):
        def tendency(time, state):
            r, excess = state
            kn = 2.4e-5 / (r * sqrt(2 * rv_t))
            resistance = (
                1000
                * rv_t
                * (1 + (b + 0.377) * kn + b * kn**2)
                / ((1 + kn) * 1228 * 2.4e-5)
            )
            speed = excess / (h + resistance) / r
            return speed, -n * 4000 * pi * r**2 * speed * rv_t / 1228

        sol = solve_ivp(tendency, (0, dt), state, rtol=1e-10, atol=1e-18)
        assert sol.success
        return sol.y[:, -1]

    n = a["chamber_m3"]
    gate = advance((x["r0_m"], x["excess"]), f["gate_s"], n)
    assert gate[0] == pytest.approx(x["r1_m"], rel=1e-8, abs=1e-30)
    post = advance(gate, f["delay_s"], n * f["retained"])
    assert post == pytest.approx(
        [a["survivor_m"], a["residual_excess"]], rel=1e-8, abs=1e-30
    )
    available = x["excess"] * 1228 / rv_t
    volume = (1 - f["retained"]) * gate[0] ** 3 + f["retained"] * a["limit_m"] ** 3
    assert 4000 * pi * n * (volume - x["r0_m"] ** 3) / 3 == pytest.approx(available)


def test_wind_reversal_and_catch(seed):
    x, y, f, a = case(2, seed)
    r = np.array(x["radii_m"])
    n = np.array(x["counts_m3"])
    v = [1.19e8 * r[0] ** 2, 8000 * r[1], 8000 * r[2], 201 * sqrt(r[3])]
    winds = [y["updraft_m_s"], f["pulse_m_s"], -0.38]
    steps = np.subtract.outer(winds, v) * np.array(f["stages_s"])[:, None]
    z = np.clip(-steps.cumsum(axis=0) / x["depth_m"], 0, 1)
    assert z[0, 1] > z[-1, 1] and z[-1, 2] > z[0, 2]
    matrix = []
    for power, name in [(0, "number"), (3, "mass")]:
        weights = n * r**power
        matrix.append(np.average([z[0], z[0] ** 2 - z[0]], weights=weights, axis=1))
        falls = [
            quad(lambda h: 1 + a["tilt"] * (2 * h - 1), 0, q)[0] for q in z.max(axis=0)
        ]
        assert np.average(falls, weights=weights) == pytest.approx(a["final_" + name])
    gain, product = np.linalg.solve(matrix, [f["caught_number"], f["caught_mass"]])
    assert gain == pytest.approx(a["capture"])
    assert product / gain == pytest.approx(a["tilt"])
    assert a["late_mass"] == pytest.approx(a["final_mass"] - f["caught_mass"] / gain)


def test_collision_moment_changes(seed):
    x, y, f, a = case(3, seed)
    r, s = x["a_m"], x["b_m"]
    c = np.cbrt(r**3 + s**3)
    m, p = y["events_m3"], a["breakup"]
    radar = x["na_m3"] * r**6 + x["nb_m3"] * s**6
    delta = m * ((1 - 2 * p / 3) * c**6 - r**6 - s**6)
    assert 1 + delta / radar == pytest.approx(f["radar_ratio"])
    radii = np.array([r, s, c, c / np.cbrt(3)])
    counts = np.array(
        [x["na_m3"] - m, x["nb_m3"] - m, m * (1 - p) * (1 - f["skim"]), 3 * m * p]
    )
    v = 8000 * radii
    v[0] = 1.19e8 * r**2
    losses = np.zeros(4)
    second, third, sixth = (counts @ radii**k for k in [2, 3, 6])
    for i, j in combinations(range(4), 2):
        d, e = radii[i], radii[j]
        events = (
            y["efficiency"]
            * pi
            * (d + e) ** 2
            * abs(v[i] - v[j])
            * counts[i]
            * counts[j]
            * f["step_s"]
        )
        losses[[i, j]] += events
        second += events * ((d**3 + e**3) ** (2 / 3) - d**2 - e**2)
        sixth += events * 2 * d**3 * e**3
    assert np.all(losses < counts)
    assert losses.sum() / 2 == pytest.approx(a["new_events_m3"])
    assert third / second == pytest.approx(a["new_reff_m"], rel=1e-8, abs=1e-30)
    assert sixth / radar == pytest.approx(a["final_radar"])


def test_survival_by_pair_type(seed):
    x, y, f, a = case(4, seed)
    areas = np.array([x["small_m2"], x["large_m2"]])
    warm, middle, cold = [
        exp(8.934 - 0.517 * (t - 273.15))
        for t in (x["warm_K"], f["mid_K"], x["cold_K"])
    ]
    p = np.array([1 - y["large_share"], y["large_share"]]) * np.exp(-warm * areas)
    p /= p.sum()
    p *= np.exp(-a["potency"] * (middle - warm) * areas)
    assert 1 - p.sum() == pytest.approx(f["mid_loss"])
    p /= p.sum()
    assert p[1] == pytest.approx(a["large_at_mid"])
    hazard = a["potency"] * (cold - middle) * np.add.outer(areas, areas)
    ice = np.outer(p, p) * -np.expm1(-hazard)
    assert ice.sum() == pytest.approx(a["pair_frozen"])
    assert 1 - ice[0, 0] / ice.sum() == pytest.approx(a["large_given_ice"])


def test_shared_time_integral(seed):
    x, y, f, a = case(5, seed)
    volumes = 4 * pi / 3 * np.array([x["small_m"], x["large_m"]]) ** 3
    weights = np.array([1 - x["large_share"], x["large_share"]])
    j1, j2 = [
        10 ** (-900.7 + 8502 * d - 26924 * d**2 + 29180 * d**3)
        for d in (x["daw1"], x["daw2"])
    ]

    def average(n, observable):
        shape = n * a["gamma_shape"]
        density = gamma(shape, scale=y["second_s"] / shape)

        def integrand(t):
            prob = -np.expm1(-volumes * (x["first_s"] * j1 + t * j2))
            return density.pdf(t) * observable(prob)

        return quad(integrand, 0, np.inf, epsabs=1e-11)[0]

    assert average(1, lambda p: 1 - p[1]) == pytest.approx(f["large_liquid"])
    n = f["cells"]
    assert average(n, lambda p: weights @ p) == pytest.approx(a["segmented_number"])
    mass = weights * volumes
    assert average(n, lambda p: mass @ p / mass.sum()) == pytest.approx(
        a["segmented_mass"]
    )
    assert average(n, np.prod) == pytest.approx(a["both_frozen"])


def test_water_transfer_and_number_optimum(seed):
    x, y, f, a = case(6, seed)
    w = x["polluted_share"]
    area = np.array([1 - w, w])
    water = y["path_kg_m2"] * (1 - a["drain"])
    paths = np.array([water, (y["path_kg_m2"] - area[0] * water) / w])
    initial = area * np.array([x["clean_m3"], x["polluted_m3"]])

    def albedos(transfer):
        numbers = (initial + np.array([1, -1]) * transfer) / area
        radii = np.cbrt(3 * paths / (4000 * pi * numbers * x["depth_m"]))
        tau = 3 * paths / (2000 * radii)
        return 1 - 2 / (2 + 0.15 * tau)

    for fraction, observed in zip(f["footprint_shares"], f["albedos"]):
        assert [1 - fraction, fraction] @ albedos(0) + a["offset"] == pytest.approx(
            observed
        )
    best = minimize_scalar(
        lambda t: -area @ albedos(t), bounds=(0, initial[1]), method="bounded"
    )
    assert best.x / initial[1] == pytest.approx(a["relocate"])
    assert -best.fun == pytest.approx(a["best_albedo"])


def test_isotope_endmember_inversion(seed):
    x, y, f, a = case(7, seed)
    split, end = y["after_warm"], x["remaining"]
    initial = np.array([x["d18O"], x["d2H"]])
    final = np.array([x["final_d18O"], y["final_d2H"]])
    mixed = np.array([f["mixed_d18O"], f["mixed_d2H"]])

    def stage(deltas, temp, retained):
        coefficients = [[1137, -0.4156, -0.0020667], [24844, -76.248, 0.052612]]
        power = np.exp(np.array(coefficients) @ [1 / temp**2, 1 / temp, 1]) - 1
        return (1 + deltas) * retained**power - 1

    middle = stage(initial, x["warm_K"], split)
    warm = (initial - split * middle) / (1 - split)
    cool = (split * middle - end * final) / (split - end)
    cool[1] += f["tag_delta"]
    sources = np.column_stack((warm - mixed, cool - mixed))
    assert np.linalg.cond(sources) < 200
    amounts = np.linalg.solve(sources, end * (mixed - final))
    assert amounts / [1 - split, split - end] == pytest.approx(
        [a["warm_return"], a["cool_return"]]
    )
    left = stage(mixed, f["third_K"], f["retained"])
    assert left[1] == pytest.approx(a["residual_d2H"])
    rain = (mixed - left * f["retained"]) / (1 - f["retained"])
    assert rain[0] == pytest.approx(a["third_d18O"])


def test_stripped_phase_profiles(seed):
    x, y, f, a = case(8, seed)
    depth = x["depth_m"]
    span = x["base_K"] - x["top_K"]

    def path(warming, liquid, stop=depth):
        def profile(z):
            t = x["base_K"] + warming - span * z / depth
            frac = min(1, max(0, (t - 245) / 25)) ** y["exponent"]
            mass = x["base_kg_m3"] + (x["top_kg_m3"] - x["base_kg_m3"]) * z / depth
            if z > a["edge_m"]:
                mass *= 1 - a["stripped"]
            return mass * (frac if liquid else 1 - frac)

        points = [a["edge_m"]] + [
            depth * (x["base_K"] + warming - t) / span for t in (270, 245)
        ]
        return quad(profile, 0, stop, points=points)[0]

    assert path(0, True) == pytest.approx(f["left_liquid"])
    assert path(0, False) == pytest.approx(f["left_ice"])
    warm = f["warming_K"]
    assert path(warm, True) == pytest.approx(a["warmed_liquid"])
    ice = f["left_liquid"] + f["left_ice"] - a["warmed_liquid"]
    assert path(warm, False, a["ice_median_m"]) == pytest.approx(ice / 2)


def test_pressure_coordinate_hydrostatics(seed):
    x, y, f, a = case(9, seed)
    rd, rv = 287.0421396862956, 461.523055858115

    def saturation(t):
        return 611.2 * exp(17.67 * (t - 273.15) / (t - 29.65))

    def height(start, temp, share, end):
        def inverse(p):
            t = temp * (p / start) ** (rd / 1005)
            rho = p * ((1 - share) / rd + share / rv) / t
            return 1 / (9.80665 * rho)

        return quad(inverse, end, start)[0]

    t0, p0 = x["T_K"], x["p_Pa"]
    share = x["RH"] * saturation(t0) / p0
    for level, pressure, altitude in [
        (f["mix_level"], f["cloud_Pa"], a["cloud_m"]),
        (f["later_level"], a["delayed_Pa"], a["delayed_m"]),
    ]:
        z = level * y["height_m"]
        p = brentq(lambda q, z=z: height(p0, t0, share, q) - z, y["pressure_Pa"], p0)
        t = t0 * (p / p0) ** (rd / 1005)
        incoming = f["env_RH"] * saturation(t + f["excess_K"]) / p
        # Mix molar ratios to dry air, then recover the partial pressure.
        ratio = np.average(
            [share / (1 - share), incoming / (1 - incoming)],
            weights=[1 - a["entrained"], a["entrained"]],
        )
        new = ratio / (1 + ratio)
        mixed = t + f["excess_K"] * a["entrained"]
        assert pressure * new == pytest.approx(
            saturation(mixed * (pressure / p) ** (rd / 1005))
        )
        assert z + height(p, mixed, new, pressure) == pytest.approx(altitude)
