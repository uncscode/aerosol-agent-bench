"""Second-stage experiments for the ten analytical aerosol problems."""

from math import exp, expm1, log, log1p, pi, sqrt
from random import Random

import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.optimize import brentq
from scipy.special import gammainc, ndtr


def _leak(u, x, y):
    a, b = y["a_s_inv"], y["b_m3_s"]
    initial, duration = y["third_m3"], x["seconds"]
    source = u(1.25, 2.0) * (a + b * initial) * initial
    target = u(0.62, 0.87)

    # Riccati solution shifted by the positive stationary concentration.
    def advance(rate):
        gap = sqrt(rate**2 + 4 * b * source)
        steady = 2 * source / (rate + gap)
        delta = initial - steady
        correction = b * delta * (-expm1(-gap * duration)) / gap
        end = steady + delta * exp(-gap * duration) / (1 + correction)
        exposure = steady * duration + log1p(correction) / b
        return end, exposure

    observed, _ = advance(a)
    rate = brentq(lambda r: advance(r)[0] / initial - target, a, 1.0)
    end, exposure = advance(rate)
    return (
        """Start two trials at the predicted third concentration. A constant particle
leak adds number per m³ per second throughout each trial. All other processes
follow the original model with unchanged b. At the original a, one interval
ends at observed_m3 (exact). Infer leak_m3_s. For a fresh trial of the same
length find the constant ventilation rate design_s_inv (s⁻¹) that leaves
target_fraction of the starting number. Give the cumulative numbers removed
per m³ by ventilation (vented_m3) and net collision losses (collided_m3)
during this design trial. Check the budget by integrating both sinks.""",
        {"observed_m3": observed, "target_fraction": target},
        {
            "leak_m3_s": source,
            "design_s_inv": rate,
            "vented_m3": rate * exposure,
            "collided_m3": initial + source * duration - end - rate * exposure,
        },
    )


def _zones(u, x, y):
    k, a = x["exchange_s_inv"], x["clean_s_inv"]
    start = np.array([y["zone1_m3"], y["zone2_m3"]])
    times = [0, 40, 120, 260, 420]
    # Columns 2 and 3 inject a unit source into one zone each.
    matrix = np.zeros((4, 4))
    matrix[:2, :2] = [[-k - a, k], [k, -k]]
    matrix[:2, 2:] = np.eye(2)
    rows = np.array([expm(matrix * t)[1] for t in times])
    baseline = rows[:, :2] @ start
    readings = (
        baseline
        + rows[:, 2 + int(u(0, 1) < 0.5)] * u(6e5, 1.8e6)
        + u(2e6, 9e6)
        + [u(-3e4, 3e4) for _ in times]
    )

    def fit(zone):
        design = np.column_stack((rows[:, 2 + zone], np.ones(len(times))))
        params = np.linalg.lstsq(design, readings - baseline, rcond=None)[0]
        error = np.linalg.norm(baseline + design @ params - readings)
        return error, zone, *params

    _, zone, source, offset = min(fit(0), fit(1))
    boost = u(0.002, 0.005)
    # Last two states integrate zone concentrations for the removal budget.
    augmented = np.zeros((5, 5))
    augmented[:2, :2] = matrix[:2, :2]
    augmented[zone, zone] -= boost
    augmented[zone, 2] = source
    augmented[3:, :2] = np.eye(2)
    result = expm(augmented * x["interval_s"]) @ [*start, 1, 0, 0]
    return (
        """From the final two-zone state, move the original ventilation back to
zone 1 and keep exchange unchanged. A constant source starts in exactly one
zone. At times_s (s since restart), a zone 2 monitor reports noisy readings_m3
with an unknown constant additive offset. Fit the source zone (source_zone,
1 or 2), strength per source-zone volume (source_m3_s, m⁻³ s⁻¹) and signed
monitor offset (offset_m3, reading minus truth in m⁻³) by unweighted least
squares in concentration. Repeat from the same restart state with this source
and an extra clean loss boost_s_inv (s⁻¹) in its zone. For interval_s seconds
give true zone 2 integrated exposure (exposure_m3_s, s m⁻³) and total removal
in both zones divided by ONE zone volume (removed_m3, m⁻³). Check against the
change in inventory and compare residuals for both source locations.""",
        {"times_s": times, "readings_m3": readings.tolist(), "boost_s_inv": boost},
        {
            "source_zone": zone + 1,
            "source_m3_s": float(source),
            "offset_m3": float(offset),
            "exposure_m3_s": float(result[4]),
            "removed_m3": float(a * result[3] + boost * result[3 + zone]),
        },
    )


def _separator(u, x, y):
    lo, hi = x["pass_m"]
    median, sigma = x["median_m"], log(x["geometric_sd"])
    cut, bypass, scale = u(1.2e-7, 1.85e-7), u(0.08, 0.35), u(0.62, 0.88)

    def transmitted(order, total):
        def cdf(d):
            return ndtr(log(d / median) / sigma - order * sigma)

        def below(d):
            return total * (cdf(d) - cdf(lo)) / (cdf(hi) - cdf(lo))

        low, mid = below(scale * cut), below(cut)
        single = mid + bypass * (total - mid)
        pair = low + bypass * (mid - low) + bypass**2 * (total - mid)
        return float(single), float(pair)

    single_n, pair_n = transmitted(0, y["number_fraction"])
    single_mass, pair_mass = transmitted(3, y["mass_kg_m3"])
    _, pair_area = transmitted(2, y["area_m2_m3"])
    return (
        """Place a separator after the bandpass. A size-independent fraction
bypasses the separator unchanged. The rest passes only below an unknown
sharp diameter cutoff inside the band. The final number as a fraction of
ambient number (single_fraction) and mass per ambient m³ (single_kg_m3,
kg m⁻³) are exact. Infer cutoff_m (m) and bypass_fraction. Add another such
separator in series with independent bypass of the same probability and
cutoff multiplied by cut_scale. Predict pair_fraction of ambient number,
pair_kg_m3 (kg m⁻³) and pair_m2_m3 (projected m² per m³) transmitted by
the whole train. Explain identifiability using the mean mass rejected and
check the prediction by integrating over diameter.""",
        {"single_fraction": single_n, "single_kg_m3": single_mass, "cut_scale": scale},
        {
            "cutoff_m": cut,
            "bypass_fraction": bypass,
            "pair_fraction": pair_n,
            "pair_kg_m3": pair_mass,
            "pair_m2_m3": pair_area,
        },
    )


def _walls(u, x, y):
    n, t, uptake = x["number_m3"], x["time_s"], x["uptake_m3_s"]
    extra, wall = n * u(0.35, 1.4), u(0.0006, 0.0024)
    release = u(0.3, 0.8)

    def partition(gas, count):
        rate = wall + uptake * count
        loss = gas * -expm1(-rate * t)
        return gas - loss, loss * wall / rate, loss * uptake / rate

    gas, stored, per_seed = partition(y["remaining_kg_m3"], n + extra)
    liquid = x["excess_kg_m3"] - gas - stored
    final, added, coat = partition(gas + release * stored, extra)
    diameter = (
        x["dry_m"] ** 3 + 6 * (per_seed + coat) / (pi * x["liquid_density_kg_m3"])
    ) ** (1 / 3)
    return (
        """Continue the original single-population run at time_s. Add an unknown
number of dry seeds identical to the original dry cores. An initially empty
wall reservoir starts taking up gas by constant first-order loss. Each seed
still takes up excess at the original rate per seed regardless of shell size.
After another time_s seconds, gas_kg_m3 and liquid_kg_m3 are exact excess gas
and total shell mass concentrations (kg m⁻³, including the original shells).
Infer added_m3 (new seeds per m³) and wall_s_inv (s⁻¹). Instantly remove just
the original tagged seeds with their shells and return release_fraction of
wall mass to the gas. Continue unchanged uptake and wall loss for another
time_s seconds. Give the new seeds' final diameter new_m (m), remaining gas
final_kg_m3 and wall inventory wall_kg_m3 (both kg m⁻³). Check overall mass
including shells on removed seeds. No other transfers occur.""",
        {"gas_kg_m3": gas, "liquid_kg_m3": liquid, "release_fraction": release},
        {
            "added_m3": extra,
            "wall_s_inv": wall,
            "new_m": diameter,
            "final_kg_m3": final,
            "wall_kg_m3": (1 - release) * stored + added,
        },
    )


def _buffer(u, x, y):
    fast, slow = x["sensor_tau_s"]
    tau, factor, width = u(35, 80), u(1.2, 2.4), u(125, 190)
    level = y["level_m3"]
    start_fast = x["readings_m3"][0] * exp(-x["shutoff_delay_s"] / fast)
    sample = u(40, 90)

    def pulse(t, residence, sensor, initial):
        # States are buffer, detector and constant upstream concentration.
        generator = [
            [-1 / residence, 0, 1 / residence],
            [1 / sensor, -1 / sensor, 0],
            [0, 0, 0],
        ]
        return expm(np.array(generator) * t) @ [0, initial, level]

    observed = pulse(sample, tau, fast, start_fast)[1]
    new_tau = tau / factor
    gas, signal, _ = pulse(width, new_tau, slow, y["slow_m3"])
    # At the maximum after switch-off the detector catches the decaying buffer.
    delay = log((gas * slow) / (signal * (slow - new_tau) + gas * new_tau)) / (
        1 / new_tau - 1 / slow
    )
    return (
        """At the end of shutoff_delay_s, without resetting either sensor, connect
both to an initially clean, perfectly mixed flow buffer with no losses.
Its inlet steps to the inferred original level for pulse_s seconds and then
to zero. The fast sensor reads sample_m3 (m⁻³) at sample_s seconds into this
pulse. Infer the buffer mean residence time buffer_s (s). Repeat from the same
sensor states with another clean buffer of equal volume and flow multiplied
by flow_factor for the whole trial. Sensor constants and inlet history are
unchanged. Find the slow sensor maximum after the pulse (peak_m3, m⁻³),
its delay from pulse end (lag_s, s) and slow_integral (s m⁻³) over the
entire repeat from pulse onset through complete washout. Check the peak
against the instantaneous buffer level and account for detector memory
in the integrated signal.""",
        {
            "pulse_s": width,
            "sample_s": sample,
            "sample_m3": float(observed),
            "flow_factor": factor,
        },
        {
            "buffer_s": tau,
            "peak_m3": float(gas * exp(-delay / new_tau)),
            "lag_s": delay,
            "slow_integral": level * width + slow * y["slow_m3"],
        },
    )


def _bypass(u, x, y):
    tanks, t = y["tanks"], x["mean_s"]
    bypass, extra = u(0.1, 0.38), u(0.0004, 0.002)
    active = 1 - bypass
    loss = x["loss_s_inv"] + extra
    gate = [u(0.7, 1.2) * t, u(2.5, 3.7) * t]

    def impulse(flow):
        turnover = flow * active * tanks / t
        rate = turnover + loss
        return active * (turnover / rate) ** tanks, rate

    recovered, rate = impulse(1)
    total = bypass + recovered
    late, rate_half = impulse(0.5)

    def window(order):
        return gammainc(order, rate_half * gate[1]) - gammainc(
            order, rate_half * gate[0]
        )

    return (
        """A modification diverts a constant fraction of total flow through an
instantaneous lossless bypass. Tank volumes stay fixed. The remaining flow
experiences an additional uniform first-order loss in all tanks. Inject a
unit impulse at the original total flow, splitting particles in proportion
to flow. Exact combined outlet data give recovered_fraction of the injection
and mean_age_s (s) among all survivors, including immediate arrivals. Infer
diverted_fraction and extra_s_inv (s⁻¹). Repeat at half total flow with
the same split and loss rates. For arrivals between the two gate_s times
(s since injection), find gate_fraction of the original injection and
conditional mean arrival time gate_age_s (s since injection). Verify the
full impulse integral independently against steady-state throughput.""",
        {
            "recovered_fraction": total,
            "mean_age_s": recovered * tanks / (rate * total),
            "gate_s": gate,
        },
        {
            "diverted_fraction": bypass,
            "extra_s_inv": extra,
            "gate_fraction": float(late * window(tanks)),
            "gate_age_s": float(tanks / rate_half * window(tanks + 1) / window(tanks)),
        },
    )


def _clipping(u, x, y):
    k, cap = y["rate_s_inv"], x["ceiling_m3"]
    start = y["initial_m3"] * exp(-2 * k * x["spacing_s"])
    amount = u(2.2, 2.7) * cap
    window, delay = u(1000, 1400), u(90, 390)
    split = u(0.25, 0.65)

    def gate(initial, duration):
        clipped = min(duration, max(0, log(initial / cap) / k))
        end = initial * exp(-k * duration)
        area = cap * clipped + (initial * exp(-k * clipped) - end) / k
        return end, area, clipped

    _, reading, _ = gate(start + amount, window)
    mid, first, t1 = gate(start + split * amount, delay)
    end, second, t2 = gate(mid + (1 - split) * amount, window - delay)
    return (
        """Immediately after the third original reading, inject an instantaneous
burst into the volume. Decay and the instantaneous ceiling remain unchanged.
The exact time mean of the clipped signal over the next window_s seconds
is mean_m3 (m⁻³). Infer burst_m3, the true concentration increment in m⁻³.
Replay from the same pre-burst state, injecting first_fraction of this
increment immediately and the rest at delay_s seconds into the same window.
Report total time spent at the ceiling saturated_s (s), mean clipped reading
split_mean_m3 (m⁻³), and the unrecorded exposure missed_integral (true minus
reported, integrated over the window in s m⁻³). Allow saturation to span
an injection. Check true exposure against the number balance.""",
        {
            "window_s": window,
            "mean_m3": reading / window,
            "first_fraction": split,
            "delay_s": delay,
        },
        {
            "burst_m3": amount,
            "saturated_s": t1 + t2,
            "split_mean_m3": (first + second) / window,
            "missed_integral": (start + amount - end) / k - first - second,
        },
    )


def _censoring(u, x, y):
    t, n, sd = x["seconds"], x["initial_m3"], x["log_sd"]
    a, b = x["rates_s_inv"]
    second, future = u(1.25, 1.6) * t, u(2.1, 2.8) * t
    rho, failure = u(0.35, 0.7), u(0.2, 0.55)
    limit = n * exp(-a * second) * u(0.8, 1.2)

    def likelihood(rate):
        error = log(x["observed_m3"] / n) + rate * t
        threshold = log(limit / n) + rate * second
        return ndtr((threshold - rho * error) / (sd * sqrt(1 - rho**2)))

    p = y["posterior_A"]
    evidence = p * likelihood(a) + (1 - p) * likelihood(b)
    updated = p * likelihood(a) / evidence
    outcomes = [
        (updated, -a * future),
        ((1 - updated) * failure, -b * future),
        ((1 - updated) * (1 - failure), -b * (second + 0.5 * (future - second))),
    ]

    def cdf(log_ratio):
        return sum(weight * ndtr((log_ratio - loc) / sd) for weight, loc in outcomes)

    quantile = brentq(lambda z: cdf(z) - 0.9, -20, 5)
    return (
        """Use the uncontrolled trajectory up to second_s (all times in s since
the original start). The second monitor reports only that its reading is
below limit_m3 (m⁻³). The first and second natural-log errors are jointly
Gaussian with the same marginal law as before and correlation rho. Find
censor_probability conditional on the original measurement and revised_A,
the probability of A after both observations. Apply the original B-only
control starting at second_s instead, with independent probability
failure_probability of doing nothing. At future_s a fresh, uncensored
monitor has independent error with the original law. Give below_probability
that its reading is below the same limit and quantile90_m3, its 90th
percentile (m⁻³), conditional on all data. Check the percentile by
recombining the conditional tail probabilities for all scenarios.""",
        {
            "second_s": second,
            "future_s": future,
            "limit_m3": limit,
            "rho": rho,
            "failure_probability": failure,
        },
        {
            "censor_probability": float(evidence),
            "revised_A": float(updated),
            "below_probability": float(cdf(log(limit / n))),
            "quantile90_m3": n * exp(quantile),
        },
    )


def _filter(u, x, y):
    counts = np.array([y["small_m3"], y["large_m3"]])
    sizes = np.array(x["diameters_m"])
    weights = counts * sizes**3
    exponent = -1 if u(0, 1) < 0.5 else 1
    depth = u(0.35, 1.25)
    penetration = np.exp(-depth * (sizes / sizes[0]) ** exponent)
    sampled = counts * penetration * x["efficiencies"]
    first = x["response"][0] @ sampled + u(-2e5, 2e5)
    turnover, target = u(0.001, 0.004), u(0.25, 0.55)
    removal = turnover * (1 - penetration)

    def fraction(time):
        return weights @ np.exp(-removal * time) / weights.sum()

    time = brentq(lambda t: fraction(t) - target, 0, 2e4)
    survivors = counts * np.exp(-removal * time)
    return (
        """Test a filter upstream of the same sampler. Its single-pass penetration
is exponential in negative optical depth. Depth varies as diameter to a
power, either −1 or +1, with unknown positive depth at the small diameter.
The sum of both measured channels total_m3 is exact but channel one alone
first_m3 is noisy (both m⁻³). Match the sum exactly under each hypothesis
and select the smaller absolute first-channel residual. Report power and
small_depth (dimensionless). Now recirculate the original unsampled aerosol
through that filter in a well-mixed closed chamber at flow per chamber
volume turnover_s_inv (s⁻¹), with no other losses or size changes. Find
time_to_target_s (s) when remaining particle volume reaches volume_target
of initial volume, large_share of that remaining volume, and channel one
reading monitor_m3 (m⁻³) from an ideal nondepleting monitor with the original
sampling and response, tapping the chamber before filtration. Compare the
two residuals and verify the volume target from both size inventories.""",
        {
            "total_m3": float(sum(sampled)),
            "first_m3": float(first),
            "turnover_s_inv": turnover,
            "volume_target": target,
        },
        {
            "power": exponent,
            "small_depth": depth,
            "time_to_target_s": time,
            "large_share": float(
                survivors[1] * sizes[1] ** 3 / (target * weights.sum())
            ),
            "monitor_m3": float(x["response"][0] @ (survivors * x["efficiencies"])),
        },
    )


def _pulse(u, x, y):
    duration, b, f = x["duration_s"], x["quadratic_m3_s"], x["pulse_survival"]
    low, high = y["lower_m3"], y["upper_m3"]
    band = [low + (high - low) * u(0.12, 0.25), high - (high - low) * u(0.1, 0.22)]
    second, g = duration * u(0.35, 0.55), u(0.4, 0.8)

    def infer(observed):
        return (1 / observed - 1 / high) * f / (b * (1 - f))

    start, stop = map(infer, reversed(band))

    def terminal(t):
        # In reciprocal number each segment contributes b times its length,
        # amplified only by subsequent pulses.
        first, last = sorted((t, second))
        middle_factor = g if t < second else f
        return 1 / (
            (1 / x["initial_m3"] + b * first) / (f * g)
            + b * (last - first) / middle_factor
            + b * (duration - last)
        )

    def average(func):
        return quad(func, start, stop, points=[second])[0] / (stop - start)

    mean = average(terminal)
    deviation = sqrt(average(lambda t: (terminal(t) - mean) ** 2))
    return (
        """Under the uniform pulse-time prior, a coarse monitor tells only that
the original terminal number lies in band_m3 (m⁻³), without other error.
Find earliest_s and latest_s, the tight compatible times in s from start.
Replay with that same unknown pulse time and add a second instantaneous
dilution at fixed_s seconds from start with survival fixed_survival.
Condition on the original monitor report only. Give probability_first
that the unknown pulse precedes the fixed one, and the conditional mean
replay_m3 and standard deviation replay_sd_m3 of terminal number (m⁻³).
Check continuity when pulses coincide and verify your uncertainty using
the second moment. Quadratic loss operates throughout both runs.""",
        {"band_m3": band, "fixed_s": second, "fixed_survival": g},
        {
            "earliest_s": start,
            "latest_s": stop,
            "probability_first": (second - start) / (stop - start),
            "replay_m3": mean,
            "replay_sd_m3": deviation,
        },
    )


_EXPERIMENTS = (
    _leak,
    _zones,
    _separator,
    _walls,
    _buffer,
    _bypass,
    _clipping,
    _censoring,
    _filter,
    _pulse,
)


def extend(index, seed, inputs, answers):
    """Generate one reproducible experiment without altering its base case."""
    if not 0 <= index < len(_EXPERIMENTS):
        raise IndexError(index)
    rng = Random(f"general-followup-{index}-{seed}")
    return _EXPERIMENTS[index](rng.uniform, inputs, answers)
