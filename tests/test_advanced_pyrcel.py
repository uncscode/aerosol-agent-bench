"""Independent forward checks for the ten linked parcel experiments."""

import json
import math
from copy import deepcopy
from statistics import NormalDist

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.stats import lognorm

from problems import advanced_pyrcel, pyrcel

RD, RV = 8.314 / 0.0289, 8.314 / 0.018
CP, L, G = 1004, 2.25e6, 9.81


def _case(index, seed):
    _, d, a = pyrcel.build(index, seed)
    _, obs, y = advanced_pyrcel.extend(index, seed, d, a)
    return d, a, obs, y


def _es(t):
    return 611.2 * math.exp(17.67 * (t - 273.15) / (t - 29.65))


def _kelvin(t):
    return (0.0761 - 0.000155 * (t - 273.15)) / (500 * RV * t)


@pytest.mark.parametrize("index", range(10))
def test_contract(index):
    _, d, a = pyrcel.build(index, 7)
    before = deepcopy((d, a))
    result = advanced_pyrcel.extend(index, 7, d, a)
    assert before == (d, a)
    assert result == advanced_pyrcel.extend(index, 7, d, a)
    prompt, obs, y = result
    assert json.loads(json.dumps(list(result), allow_nan=False)) == list(result)
    assert 3 <= len(y) <= 5 and y.keys().isdisjoint(a)
    assert all(k in prompt for k in (*obs, *y))
    assert all(type(v) is float and abs(v) > 1e-30 for v in y.values())
    other = _case(index, 2**49 + 42)
    assert other[2] != obs and other[3] != y


@pytest.mark.parametrize("seed", [7, 42])
def test_drainage_water_and_energy(seed):
    d, a, obs, y = _case(0, seed)

    def vapor(t, rh=1):
        return 0.622 / ((d["P_Pa"] / (_es(t) * rh)) - 1)

    wet = vapor(a["final_K"])
    dry = vapor(d["warm_K"], y["entrained_RH"])
    fog = wet + (1 - y["drained_fraction"]) * a["liquid_kg_kg"]
    x = np.array(obs["x"])
    residual = obs["total_kg_kg"] - ((1 - x) * fog + x * dry)
    assert abs(sum(residual)) + abs(x @ residual) < 1e-14
    for ratio, liquid in [(1, 0), (0.5, y["half_liquid_kg_kg"])]:
        f = ratio * y["clearing_fraction"]
        steam = (1 - f) * fog + f * dry - liquid
        energy = (1 - f) * (CP * a["final_K"] + L * wet) + f * (
            CP * d["warm_K"] + L * dry
        )
        t = (energy - L * steam) / CP
        assert vapor(t) == pytest.approx(steam, rel=1e-10)
        if liquid:
            assert t == pytest.approx(y["half_K"])


@pytest.mark.parametrize("seed", [7, 42])
def test_pulse_forward_integration(seed):
    d, a, obs, y = _case(1, seed)

    def advance(r, level, time):
        def rhs(_, state):
            wet = state[0]
            ratio = (d["dry_m"] / wet) ** 3
            equilibrium = (
                math.exp(_kelvin(d["T_K"]) / wet)
                * (1 - ratio)
                / (1 - ratio + d["kappa"] * ratio)
            )
            return [
                y["G_inf"] * (1 + level * d["S"] - equilibrium) / (wet + y["length_m"])
            ]

        sol = solve_ivp(rhs, (0, time), [r], rtol=1e-10, atol=1e-19)
        assert sol.success
        return sol.y[0, -1]

    start = a["stable_m"]
    f0, f1 = obs["pulse_factor"]
    middle = advance(start, f0, obs["time_s"][0])
    for r, f in [
        (middle, obs["mass_fraction"][0]),
        (advance(start, f1, obs["time_s"][1]), obs["mass_fraction"][1]),
    ]:
        assert 4000 * math.pi / 3 * (r**3 - start**3) == pytest.approx(
            f * a["water_kg"], rel=1e-7, abs=0
        )
    restart = advance(middle, 1, obs["gap_s"])
    assert restart == pytest.approx(y["restart_m"], rel=1e-7, abs=0)
    for r, t in [(restart, y["finish_s"]), (start, y["uninterrupted_s"])]:
        assert advance(r, f1, t) == pytest.approx(a["unstable_m"], rel=1e-7, abs=0)


@pytest.mark.parametrize("seed", [7, 42])
def test_line_transmission_by_quadrature(seed):
    d, a, obs, y = _case(2, seed)

    def moments(order, cut, factor=1):
        total = through = 0
        for i, (n, mu, g) in enumerate(zip(d["N_m3"], d["median_m"], d["gsd"])):
            n *= factor if i else 1
            dist = lognorm(math.log(g), scale=mu * 1e7)
            total += n * dist.moment(order)
            through += (
                n * quad(lambda r, dist=dist: r**order * dist.pdf(r), 0, cut * 1e7)[0]
            )
        return total, through

    b, t = y["bypass_fraction"], y["tube_survival"]

    def output(order, f=1):
        total, sharp = moments(order, y["safe_m"], f)
        return t * (b * total + (1 - b) * sharp), total

    design = np.array(
        [
            sharp / total
            for total, sharp in (moments(j, a["cutoff_m"]) for j in obs["orders"])
        ]
    )
    residual = obs["transmission"] - t * (b + (1 - b) * design)
    assert abs(sum(residual)) + abs(residual @ design) < 1e-8
    ratios = [
        line / total for line, total in (output(3), output(3, obs["coarse_factor"]))
    ]
    assert max(ratios) == pytest.approx(obs["mass_limit"])
    assert output(0)[0] == pytest.approx(y["line_m3"])
    assert output(3)[0] / output(2)[0] * 1e-7 == pytest.approx(
        y["line_effective_m"], rel=1e-7, abs=0
    )


def _growth(t, p, r, rho, ac):
    diff = 2.11e-5 * (t / 273) ** 1.94 / (1.01325e-5 * p)
    cond = (4.39 + 0.071 * t) / 1000
    diff /= 1 + diff * math.sqrt(2 * math.pi / (RV * t)) / (ac * r)
    cond /= 1 + cond * math.sqrt(2 * math.pi / (RD * t)) / (0.96 * rho * CP * r)
    return 0.001 / (RV * t / (_es(t) * diff) + L * (L / (RV * t) - 1) / (t * cond))


@pytest.mark.parametrize("seed", [7, 42])
def test_film_forward_times(seed):
    d, a, obs, y = _case(3, seed)
    t, p, s = d["T_K"], d["P_Pa"], d["S"]

    def time(end, pressure, level):
        rho = pressure / (RD * t * (1 + 0.61 * 0.622 * (1 + level) * _es(t) / pressure))

        def dt_dr(r):
            ac = d["accom"] if r < y["switch_m"] else y["film_accom"]
            return (
                r
                / _growth(t, pressure, r, rho, ac)
                / (level - math.expm1(_kelvin(t) / r))
            )

        return quad(dt_dr, d["initial_m"], end, points=[y["switch_m"]])[0]

    assert time(obs["gate_m"], p, s) == pytest.approx(obs["gate_s"])
    assert time(d["final_m"], p, s) == pytest.approx(a["growth_s"] + obs["delay_s"])
    assert time(d["final_m"], p, 2 * s) == pytest.approx(y["control_s"])
    assert time(y["reached_m"], obs["reduced_P_Pa"], s) == pytest.approx(a["growth_s"])
    assert y["added_kg"] == pytest.approx(
        4000 * math.pi / 3 * (y["reached_m"] ** 3 - d["initial_m"] ** 3),
        rel=1e-7,
        abs=0,
    )


@pytest.mark.parametrize("seed", [7, 42])
def test_separator_balances(seed):
    d, a, obs, y = _case(4, seed)
    t, p, s = d["T_K"], d["P_Pa"], d["S"]
    gamma = p * RV / (RD * _es(t)) + L**2 / (CP * RV * t**2)
    alpha = gamma * a["net_kg_kg_s"] / a["updraft_m_s"]
    rho_d = (p - (1 + s) * _es(t)) / (RD * t)
    small = 4000 * math.pi * d["N_m3"][0] * d["wet_m"][0] ** 2 * a["small_m_s"] / rho_d
    net = small + y["retained"] * (a["net_kg_kg_s"] - small)
    speed = y["observed_speed_m_s"]
    assert alpha * speed - gamma * net == pytest.approx(obs["observed_S_s"])
    assert L * net - G * speed == pytest.approx(CP * obs["observed_K_s"])
    new = y["balanced_S"]
    e = (1 + new) * _es(t)
    rho = p / (RD * t * (1 + 0.61 * (RD / RV) * e / (p - e)))
    r = d["wet_m"][1]
    eq = math.exp(_kelvin(t) / r) / (1 + d["kappa"][1] / ((r / d["dry_m"][1]) ** 3 - 1))
    growth = _growth(t, p, r, rho, d["accom"]) * (1 + new - eq) / r
    large = (
        4000
        * math.pi
        * r
        * r
        * growth
        * d["N_m3"][1]
        * y["retained"]
        * RD
        * t
        / (p - e)
    )
    assert large == pytest.approx(y["large_kg_kg_s"], rel=1e-7, abs=0)
    source = alpha * a["updraft_m_s"] + (obs["reservoir_S"] - new) / obs["exchange_s"]
    assert source == pytest.approx(gamma * y["latent_K_s"] * CP / L)


@pytest.mark.parametrize("seed", [42, 67])
def test_sensor_with_and_without_tail(seed):
    d, a, obs, y = _case(5, seed)

    def flight(stretch):
        duration = d["duration_s"] * stretch

        def rhs(time, state):
            t, s, reading = state
            v = (
                d["start_m_s"] / stretch * (1 - 2 * time / duration)
                if time < duration
                else 0
            )
            alpha = G / t * (L / (CP * RV * t) - 1 / RD)
            return -G * v / CP, alpha * v, (s - reading) / y["lag_s"]

        return solve_ivp(
            rhs,
            (0, 3 * duration),
            [d["T_K"], d["S_initial"], d["S_initial"]],
            rtol=1e-10,
            atol=1e-13,
            dense_output=True,
            events=(lambda t, z: z[2], lambda t, z: z[1] - z[2]),
        )

    ref = flight(1)
    duration = d["duration_s"]
    assert ref.sol(duration / 2)[2] == pytest.approx(a["S_max"] - obs["deficit"])
    assert ref.sol(duration)[2] - d["S_initial"] == pytest.approx(y["end_excess"])
    scaled = flight(obs["stretch"])
    (start, end), peaks = scaled.t_events
    assert (end > duration * obs["stretch"]) == (seed == 42)
    assert end - start == pytest.approx(y["indicated_s"])
    assert peaks[-1] == pytest.approx(y["peak_s"])
    assert scaled.sol(peaks[-1])[2] == pytest.approx(y["peak_reading"])


@pytest.mark.parametrize("seed", [7, 42])
def test_coating_core_distribution(seed):
    d, a, obs, y = _case(6, seed)
    mu, h = d["median_m"], math.log(a["gsd"])
    kelvin = _kelvin(d["test_K"])

    def tail(s, width, k, order=0):
        def drive(z):
            r = mu * math.exp(z * h)
            wet = r + width
            kappa = k + (a["kappa"] - k) * (r / wet) ** 3
            return s - 2 * kelvin / (3 * math.sqrt(3 * kappa * wet**3 / kelvin))

        cutoff = -10 if drive(-10) >= 0 else brentq(drive, -10, 10)

        def weighted(z):
            return NormalDist().pdf(z) * math.exp(order * h * z)

        return quad(weighted, cutoff, 10)[0] / quad(weighted, -10, 10)[0]

    def fit(k):
        bare = np.array([tail(s, 0, k) for s in obs["scan_S"]])
        change = np.array([tail(s, obs["shell_m"], k) for s in obs["scan_S"]]) - bare
        excess = np.array(obs["scan_m3"]) / d["N_m3"] - bare
        f = np.clip(np.linalg.lstsq(change[:, None], excess, rcond=None)[0][0], 0, 1)
        return (
            np.linalg.norm(excess - f * change) * d["N_m3"] / math.sqrt(len(bare)),
            k,
            f,
        )

    assert min(map(fit, [0.08, 0.8])) == pytest.approx(
        (y["rms_m3"], y["shell_kappa"], y["coated_fraction"])
    )
    f, s, k = y["coated_fraction"], y["required_S"], y["shell_kappa"]
    for order, expected in [
        (0, obs["target_fraction"]),
        (3, y["core_volume_fraction"]),
    ]:
        activated = (1 - f) * tail(s, 0, k, order) + f * tail(
            s, 2 * obs["shell_m"], k, order
        )
        assert activated == pytest.approx(expected)


@pytest.mark.parametrize("seed", [7, 42])
def test_bin_survival_and_volume(seed):
    d, a, obs, y = _case(7, seed)
    kelvin = _kelvin(d["T_K"])
    first = twice = new = remaining = volume = 0
    for dry, r, n in zip(d["dry_m"], d["wet_m"], d["N_m3"]):
        rc = math.sqrt(3 * d["kappa"] * dry**3 / kelvin)
        sc = 2 * kelvin / (3 * rc)
        if sc <= d["S_max"] and r >= rc:
            continue
        scale = (rc**2 - r**2) / (2 * y["kinetic_m2_s"])
        survival = math.exp(-obs["hold_s"] * max(d["S_max"] - sc, 0) / scale)
        first += n * survival
        twice += n * survival**2
        left = n * survival * math.exp(-y["extra_s"] * (obs["boost_S"] - sc) / scale)
        remaining += left
        volume += left * 4 * math.pi / 3 * dry**3
        if sc > d["S_max"]:
            new += n - left
    total = sum(d["N_m3"])
    assert a["crossed_m3"] < obs["seen_m3"] < y["double_m3"] < a["eq_m3"]
    assert total - first == pytest.approx(obs["seen_m3"])
    assert total - twice == pytest.approx(y["double_m3"])
    assert remaining == pytest.approx(first * (1 - obs["catch_fraction"]))
    assert new == pytest.approx(y["newcomers_m3"])
    assert volume == pytest.approx(y["pending_volume"], rel=1e-8, abs=0)


@pytest.mark.parametrize("seed", [7, 42])
def test_pairing_replay_with_changed_modes(seed):
    d, a, obs, y = _case(8, seed)

    # Replay the base two-mode reference with physical radii and numbers
    # after scrubbing and coalescence, independently of follow-up scaling.
    def replay(group, speed):
        values = iter(
            [
                d["median_m"][0],
                d["median_m"][1] * group ** (1 / 3),
                *d["gsd"],
                d["N_m3"][0],
                d["N_m3"][1] * y["survival"] / group,
                d["T_K"],
                d["P_Pa"],
                speed,
                *d["kappa"],
            ]
        )
        return pyrcel._competition(lambda lo, hi: next(values))[2]

    scrubbed = replay(1, d["speed_m_s"])
    assert scrubbed["displaced_m3"] == pytest.approx(
        a["displaced_m3"] * obs["loss_ratio"]
    )
    control = replay(2, d["speed_m_s"])
    restore = replay(2, y["restore_m_s"])
    assert restore["displaced_m3"] + restore["gain_m3"] == pytest.approx(y["paired_m3"])
    f = y["paired_m3"] * 2 / (d["N_m3"][1] * y["survival"])
    z = NormalDist().inv_cdf(f)
    # Infer the original peak from mode 1 activation before any intervention.
    active = (a["gain_m3"] + a["displaced_m3"]) / d["N_m3"][1]
    z1 = NormalDist().inv_cdf(active)
    ratio = (
        math.sqrt(d["kappa"][1] / d["kappa"][0])
        * (d["median_m"][1] / d["median_m"][0]) ** 1.5
    )
    z0 = (1.5 * z1 * math.log(d["gsd"][1]) - math.log(a["S_ratio"] * ratio)) / (
        1.5 * math.log(d["gsd"][0])
    )
    clean = d["N_m3"][0] * NormalDist().cdf(z0)
    assert clean + control["gain_m3"] == pytest.approx(y["control_m3"])
    volumes = []
    for i, count in enumerate(
        [clean - control["displaced_m3"], control["gain_m3"] + control["displaced_m3"]]
    ):
        number = d["N_m3"][i] * (y["survival"] / 2 if i else 1)
        mu = d["median_m"][i] * (i + 1) ** (1 / 3)
        dist = lognorm(math.log(d["gsd"][i]), scale=mu * 1e7)
        cut = dist.isf(count / number)
        volumes.append(
            number * quad(lambda r, dist=dist: r**3 * dist.pdf(r), cut, np.inf)[0]
        )
    assert volumes[0] / sum(volumes) == pytest.approx(y["control_volume_share"])
    assert z == pytest.approx(
        z1 - math.log(a["S_ratio"] / math.sqrt(2)) / (1.5 * math.log(d["gsd"][1]))
    )


@pytest.mark.parametrize("seed", [7, 42])
def test_dose_both_growth_laws(seed):
    d, a, obs, y = _case(9, seed)
    edges = np.exp(
        np.linspace(math.log(d["lower_m"]), math.log(d["upper_m"]), d["bins"] + 1)
    )
    pdf = sum(
        n * lognorm.pdf(edges, math.log(g), scale=mu)
        for n, mu, g in zip(d["N_m3"], d["median_m"], d["gsd"])
    )
    n = a["count_factor"] * np.diff(edges) * (pdf[:-1] + pdf[1:]) / 2
    r = a["radius_factor"] * np.sqrt(edges[1:] * edges[:-1])

    def volume(x, end):
        return 4 * math.pi / 3 * sum(n[:end] * (x**3 - r[:end] ** 3))

    def radius(x, p, step):
        return x + step if p == 1 else np.sqrt(x**2 + 2e-7 * step)

    def error(p):
        step = brentq(
            lambda b: volume(radius(r, p, b), None) - obs["added_volume"],
            0,
            1e-6,
            xtol=1e-22,
        )
        return (
            abs(
                4 * math.pi * sum(n * radius(r, p, step) ** 2)
                - obs["measured_area_m_inv"]
            ),
            p,
            step,
        )

    _, power, step = min(map(error, [1, 2]))
    assert power == y["power"]
    assert step / obs["exposure_s"] == pytest.approx(
        y["reference_m_s"], rel=1e-8, abs=0
    )
    final = radius(r[:-2], power, y["exhaustion_s"] * y["reference_m_s"])
    assert volume(final, -2) == pytest.approx(
        obs["added_volume"] * obs["dose_factor"], rel=1e-8, abs=0
    )
    assert 4 * math.pi * sum(n[:-2] * final**2) == pytest.approx(y["final_area_m_inv"])
    assert np.average(final, weights=n[:-2] * final**6) == pytest.approx(
        y["optical_m"], rel=1e-8, abs=0
    )
