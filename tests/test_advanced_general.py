"""Replay the public analytical extensions using independent physical checks."""

import json
from copy import deepcopy
from math import exp, isfinite, log, pi, sqrt
from statistics import NormalDist

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.stats import gamma

from problems.advanced_general import extend
from problems.general import build


@pytest.fixture(params=[123, 987, 42])
def seed(request):
    return request.param


def experiment(index, seed):
    _, x, y = build(index, seed)
    before = deepcopy((x, y))
    prompt, data, answers = extend(index, seed, x, y)
    assert (x, y) == before
    assert extend(index, seed, x, y) == (prompt, data, answers)
    assert 3 <= len(answers) <= 5
    assert answers.keys().isdisjoint(y)
    assert all(key in prompt for key in answers.keys() | data.keys())
    assert all(type(v) in (float, int) and isfinite(v) for v in answers.values())
    json.dumps((data, answers), allow_nan=False)
    return x, y, data, answers


def integrate(rhs, initial, times):
    result = solve_ivp(
        rhs,
        (0, times[-1]),
        initial,
        t_eval=times,
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
    )
    assert result.success
    return result.y


def close(values):
    return pytest.approx(values, rel=1e-7, abs=1e-30)


def test_leak_integrated_sinks(seed):
    x, y, d, z = experiment(0, seed)
    start = y["third_m3"]

    def run(rate):
        def rhs(t, state):
            vent, collisions = rate * state[0], y["b_m3_s"] * state[0] ** 2
            return [z["leak_m3_s"] - vent - collisions, vent, collisions]

        return integrate(rhs, [start, 0, 0], [x["seconds"]])[:, -1]

    assert run(y["a_s_inv"])[0] == close(d["observed_m3"])
    assert run(z["design_s_inv"]) == close(
        [start * d["target_fraction"], z["vented_m3"], z["collided_m3"]]
    )


def test_zone_source_selection_and_inventory(seed):
    x, y, d, z = experiment(1, seed)
    initial = [y["zone1_m3"], y["zone2_m3"], 0]
    a, k = x["clean_s_inv"], x["exchange_s_inv"]

    def run(zone, strength, times, boost=0):
        def rhs(t, state):
            one, two, _ = state
            exchange = k * (one - two)
            rates = [-exchange - a * one, exchange, two]
            rates[zone - 1] += strength - boost * state[zone - 1]
            return rates

        return integrate(rhs, initial, times)

    times = d["times_s"]
    residual = d["readings_m3"] - run(1, 0, times)[1]
    fits = []
    for zone in (1, 2):
        signal = run(zone, 1e6, times)[1] - run(zone, 0, times)[1]
        slope, offset = np.polyfit(signal, residual, 1)
        fits.append(
            (
                np.linalg.norm(residual - slope * signal - offset),
                zone,
                slope * 1e6,
                offset,
            )
        )
    _, zone, source, offset = min(fits)
    assert zone == z["source_zone"]
    assert [source, offset] == close([z["source_m3_s"], z["offset_m3"]])
    t = x["interval_s"]
    one, two, integral = run(zone, source, [t], d["boost_s_inv"])[:, -1]
    assert integral == close(z["exposure_m3_s"])
    assert sum(initial) + source * t - one - two == close(z["removed_m3"])


def test_separator_direct_log_diameter_quadrature(seed):
    x, _, d, z = experiment(2, seed)
    normal = NormalDist(log(x["median_m"]), log(x["geometric_sd"]))
    cut = z["cutoff_m"]
    reduced = cut * d["cut_scale"]
    bypass = z["bypass_fraction"]

    def moment(order, stages):
        def density(s):
            weight = bypass if exp(s) >= cut else 1
            if stages == 2 and exp(s) >= reduced:
                weight *= bypass
            return normal.pdf(s) * exp(order * s) * weight

        return quad(
            density,
            *map(log, x["pass_m"]),
            points=[log(cut), log(reduced)],
            epsabs=1e-35,
        )[0]

    mass = x["number_m3"] * x["density_kg_m3"] * pi / 6
    assert moment(0, 1) == close(d["single_fraction"])
    assert mass * moment(3, 1) == close(d["single_kg_m3"])
    assert moment(0, 2) == close(z["pair_fraction"])
    assert mass * moment(3, 2) == close(z["pair_kg_m3"])
    assert pi / 4 * x["number_m3"] * moment(2, 2) == close(z["pair_m2_m3"])


def test_wall_mass_before_and_after_removal(seed):
    x, y, d, z = experiment(3, seed)
    n, m = x["number_m3"], z["added_m3"]
    gas = d["gas_kg_m3"]
    wall = x["excess_kg_m3"] - gas - d["liquid_kg_m3"]
    loss = y["remaining_kg_m3"] - gas
    rate = log(y["remaining_kg_m3"] / gas) / x["time_s"]
    assert wall / loss * rate == close(z["wall_s_inv"])
    assert (1 - wall / loss) * rate / x["uptake_m3_s"] - n == close(m)
    dry = x["dry_m"]
    scale = pi / 6 * x["liquid_density_kg_m3"]
    removed = n * (scale * (y["outer_m"] ** 3 - dry**3) + (loss - wall) / (m + n))
    left = m * scale * (z["new_m"] ** 3 - dry**3)
    assert removed + left + z["wall_kg_m3"] + z["final_kg_m3"] == close(
        x["excess_kg_m3"]
    )
    gas += wall * d["release_fraction"]
    final_rate = z["wall_s_inv"] + m * x["uptake_m3_s"]
    assert gas * exp(-final_rate * x["time_s"]) == close(z["final_kg_m3"])
    assert wall * (1 - d["release_fraction"]) + (gas - z["final_kg_m3"]) * z[
        "wall_s_inv"
    ] / final_rate == close(z["wall_kg_m3"])


def test_buffer_transient_and_washout(seed):
    x, y, d, z = experiment(4, seed)
    fast, slow = x["sensor_tau_s"]
    initial = [
        0,
        x["readings_m3"][0] * exp(-x["shutoff_delay_s"] / fast),
        y["slow_m3"],
        0,
    ]

    def run(state, duration, level, tau):
        def rhs(t, state):
            buf, f, s, _ = state
            return [(level - buf) / tau, (buf - f) / fast, (buf - s) / slow, s]

        return integrate(rhs, state, [duration])[:, -1]

    assert run(initial, d["sample_s"], y["level_m3"], z["buffer_s"])[1] == close(
        d["sample_m3"]
    )
    tau = z["buffer_s"] / d["flow_factor"]
    end = run(initial, d["pulse_s"], y["level_m3"], tau)
    assert end[0] > end[2]
    peak = run(end, z["lag_s"], 0, tau)
    assert peak[0] == close(z["peak_m3"])
    assert peak[2] == close(z["peak_m3"])
    assert run(end, 35 * slow, 0, tau)[3] == close(z["slow_integral"])


def test_tank_impulse_by_survival_weighting(seed):
    x, y, d, z = experiment(5, seed)
    bypass = z["diverted_fraction"]
    active = 1 - bypass
    loss = x["loss_s_inv"] + z["extra_s_inv"]

    def moments(flow, start, stop):
        pdf = gamma(y["tanks"], scale=x["mean_s"] / (flow * active * y["tanks"])).pdf

        def density(t):
            return active * pdf(t) * exp(-loss * t)

        return quad(density, start, stop)[0], quad(
            lambda t: t * density(t), start, stop
        )[0]

    survival, age = moments(1, 0, np.inf)
    assert survival + bypass == close(d["recovered_fraction"])
    assert age / (survival + bypass) == close(d["mean_age_s"])
    portion, age = moments(0.5, *d["gate_s"])
    assert portion == close(z["gate_fraction"])
    assert age / portion == close(z["gate_age_s"])


# Include sustained clipping across the second injection (0) and a first
# injection that never reaches the ceiling (23).
@pytest.mark.parametrize("seed", [0, 23, 123, 987, 42])
def test_split_clipping_quadrature(seed):
    x, y, d, z = experiment(6, seed)
    k, ceiling, duration = y["rate_s_inv"], x["ceiling_m3"], d["window_s"]
    initial = x["reported_m3"][-1]

    def read(share):
        def true(t):
            first = (initial + share * z["burst_m3"]) * exp(-k * t)
            if t < d["delay_s"]:
                return first
            return first + (1 - share) * z["burst_m3"] * exp(-k * (t - d["delay_s"]))

        delay = d["delay_s"]
        points = [0, delay, duration]
        for a, b in [(0, np.nextafter(delay, 0)), (delay, duration)]:
            if true(a) > ceiling > true(b):
                points.append(brentq(lambda t: true(t) - ceiling, a, b))

        def area(func):
            return quad(func, 0, duration, points=points)[0]

        return (
            area(lambda t: min(ceiling, true(t))) / duration,
            area(lambda t: true(t) > ceiling),
            area(lambda t: max(0, true(t) - ceiling)),
        )

    assert read(1)[0] == close(d["mean_m3"])
    assert read(d["first_fraction"]) == close(
        [z["split_mean_m3"], z["saturated_s"], z["missed_integral"]]
    )


def test_censoring_by_joint_density_and_tail(seed):
    x, _, d, z = experiment(7, seed)
    n, sd, rho = x["initial_m3"], x["log_sd"], d["rho"]
    rates = x["rates_s_inv"]
    normal = NormalDist()
    observed, joint = [], []
    for rate, prior in zip(rates, (x["prior_A"], 1 - x["prior_A"])):
        first = (log(x["observed_m3"] / n) + rate * x["seconds"]) / sd
        limit = (log(d["limit_m3"] / n) + rate * d["second_s"]) / sd

        def density(second, first=first):
            return normal.pdf(second) * NormalDist(rho * second, sqrt(1 - rho**2)).pdf(
                first
            )

        observed.append(prior * normal.pdf(first))
        joint.append(prior * quad(density, -np.inf, limit, epsabs=1e-40)[0])
    assert sum(joint) / sum(observed) == close(z["censor_probability"])
    assert joint[0] / sum(joint) == close(z["revised_A"])

    def tail(threshold):
        total = 0
        for index, rate in enumerate(rates):
            for failure, prob in [
                (True, d["failure_probability"]),
                (False, 1 - d["failure_probability"]),
            ]:
                effective = d["future_s"]
                if index == 1 and not failure:
                    effective -= 0.5 * (effective - d["second_s"])
                total += (
                    joint[index]
                    * prob
                    * normal.cdf((-rate * effective - log(threshold / n)) / sd)
                )
        return total / sum(joint)

    assert tail(z["quantile90_m3"]) == close(0.1)
    assert 1 - tail(d["limit_m3"]) == close(z["below_probability"])


def test_filter_hypotheses_and_poisson_passes(seed):
    x, y, d, z = experiment(8, seed)
    bins = np.array([y["small_m3"], y["large_m3"]])
    diameters = np.array(x["diameters_m"])

    def monitor(counts):
        return x["response"] @ (counts * x["efficiencies"])

    errors = {}
    for power in (-1, 1):
        ratio = (diameters / diameters[0]) ** power
        depth = brentq(
            lambda v, ratio=ratio: (
                sum(monitor(bins * np.exp(-ratio * v))) - d["total_m3"]
            ),
            0,
            10,
        )
        penetration = np.exp(-depth * ratio)
        errors[power] = abs(monitor(bins * penetration)[0] - d["first_m3"])
        if power == z["power"]:
            assert depth == close(z["small_depth"])
            # Explicitly mix over the random number of passes through the filter.
            mean = d["turnover_s_inv"] * z["time_to_target_s"]
            term = bins * exp(-mean)
            final = term.copy()
            for i in range(1, 100):
                term = term * mean * penetration / i
                final += term
            volumes = final * diameters**3
            assert sum(volumes) / sum(bins * diameters**3) == close(d["volume_target"])
            assert volumes[1] / sum(volumes) == close(z["large_share"])
            assert monitor(final)[0] == close(z["monitor_m3"])
    assert min(errors, key=errors.get) == z["power"]


def test_pulse_replay_piecewise_exact_moments(seed):
    x, _, d, z = experiment(9, seed)
    start, stop, fixed = z["earliest_s"], z["latest_s"], d["fixed_s"]
    assert 0 < start < fixed < stop < x["duration_s"]
    assert (fixed - start) / (stop - start) == close(z["probability_first"])

    def evolve(t, replay=True):
        pulses = [(t, x["pulse_survival"]), (x["duration_s"], 1)]
        if replay:
            pulses.append((fixed, d["fixed_survival"]))
        count, last = x["initial_m3"], 0
        for time, factor in sorted(pulses):
            count *= factor / (1 + count * x["quadratic_m3_s"] * (time - last))
            last = time
        return count

    assert [evolve(stop, False), evolve(start, False)] == close(d["band_m3"])
    mean = second = 0
    # Reciprocal terminal number is affine on each ordering interval.
    for a, b in [(start, fixed), (fixed, stop)]:
        left, right = evolve(a), evolve(b)
        weight = (b - a) / (stop - start)
        mean += weight * log(left / right) / (1 / right - 1 / left)
        second += weight * left * right
    assert mean == close(z["replay_m3"])
    assert sqrt(second - mean**2) == close(z["replay_sd_m3"])
