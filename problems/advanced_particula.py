"""Synthetic inverse experiments and interventions for the ten aerosol cases."""

import random
from math import exp, expm1, log, pi, prod, sqrt

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm
from scipy.optimize import brentq
from scipy.special import exprel, ndtr

from .particula import _R, _sphere


def _noisy_fit(u, design, truth, relative_noise, max_shift):
    """Limit noise amplification so the unconstrained fit stays physical."""
    clean = design @ truth
    noise = clean * [u(-relative_noise, relative_noise) for _ in clean]
    shift = np.linalg.lstsq(design, noise, rcond=None)[0]
    observed = clean + noise / max(1.0, max(abs(shift)) / max_shift)
    return observed, np.linalg.lstsq(design, observed, rcond=None)[0]


def _collisions(u, x, a):
    # At fixed populations the crossover fixes the two aggregate contributions.
    epsilon = x["epsilon_m2_s3"]
    brown = a["events_m3_s"] / (1 + sqrt(epsilon / a["crossover_m2_s3"]))
    shear = a["events_m3_s"] - brown
    factors = np.array([0.04, 0.36, 2.25, 9.0])
    design = np.column_stack((np.full(4, brown), shear * np.sqrt(factors)))
    observed, (b, s) = _noisy_fit(
        u, design, [u(0.55, 0.9), u(0.25, 0.65)], relative_noise=0.015, max_shift=0.05
    )

    # Resolve the Brownian diagonal from single-size Fuchs transport. The
    # off-diagonal follows from the original unlike-event measurement.
    radius = np.array(x["radii_m"])
    n = np.array(x["numbers_m3"])
    t = x["temperature_K"]
    mu = 1.716e-5 * (t / 273.15) ** 1.5 * 383.55 / (t + 110.4)
    path = mu / x["pressure_Pa"] * sqrt(pi * _R * t / (2 * 0.0289644))
    slip = 1 + path / radius * (1.257 + 0.4 * np.exp(-1.1 * radius / path))
    kt = 1.380649e-23 * t
    d = kt * slip / (6 * pi * mu * radius)
    speed = np.sqrt(6 * kt / (pi**2 * x["density_kg_m3"] * radius**3))
    jump = 8 * d / (pi * speed)
    overshoot = ((2 * radius + jump) ** 3 - (4 * radius**2 + jump**2) ** 1.5) / (
        6 * radius * jump
    ) - 2 * radius
    diagonal = 1 / (
        1 / (8 * pi * d * (2 * radius + sqrt(2) * overshoot))
        + 1 / (4 * pi * radius**2 * sqrt(2) * speed)
    )
    sizes = np.add.outer(radius, radius)
    shear_kernel = sqrt(8 * pi * epsilon * x["air_kg_m3"] / (15 * mu)) * sizes**3
    cross = a["events_m3_s"] * a["cross_fraction"] / n.prod() - shear_kernel[0, 1]
    brown_kernel = np.array([[diagonal[0], cross], [cross, diagonal[1]]])
    multiplier, boost, duration = u(150, 400), u(2, 6), u(1800, 3600)
    kernel = b * brown_kernel + s * sqrt(boost) * shear_kernel
    initial = n * multiplier

    def rhs(_, state):
        parents = state[:2]
        return [*(-parents * (kernel @ parents)), kernel[0, 1] * parents.prod()]

    final = solve_ivp(rhs, (0, duration), [*initial, 0], rtol=1e-11, atol=1e-6).y[:, -1]
    return (
        (
            "Sticking probabilities now depend only on collision mechanism. "
            "Fit brown_stick and shear_stick by unweighted least squares on noisy initial "
            "successful event rates observed_m3_s (per m³ per s) at the original numbers "
            "and respective dissipation multiples epsilon_factors. In a fresh batch "
            "multiply both original numbers by concentration_factor and original "
            "dissipation by batch_factor. "
            "Immediately remove each successful pair as one inert aggregate. Failed "
            "encounters change nothing. Use continuous well-mixed kinetics for batch_s "
            "seconds. Report cumulative unlike aggregates cross_m3 (per m³), residual "
            "parent number fraction parents_left and residual parent mass fraction "
            "mass_left. Verify total aggregate production by counting parent losses."
        ),
        {
            "epsilon_factors": factors.tolist(),
            "observed_m3_s": observed.tolist(),
            "concentration_factor": multiplier,
            "batch_factor": boost,
            "batch_s": duration,
        },
        {
            "brown_stick": b,
            "shear_stick": s,
            "cross_m3": final[2],
            "parents_left": final[:2].sum() / initial.sum(),
            "mass_left": (final[:2] @ radius**3) / (initial @ radius**3),
        },
    )


def _chamber(u, x, a):
    vent = a["flow_m3_s"] / prod(x["dimensions_m"])
    wall = -log(a["survival"]) / x["duration_s"] - vent
    start = [a["survival"], a["wall_fraction"], 1 - a["survival"] - a["wall_fraction"]]
    k = u(0.0003, 0.0015)
    chase, purge, sealed = u(500, 1000), u(400, 900), u(1200, 1800)
    boost = u(3, 6)

    def advance(state, duration, flow):
        matrix = [[-wall - flow, k, 0], [wall, -k, 0], [flow, 0, 0]]
        return expm(np.array(matrix) * duration) @ state

    air, surface, _ = advance(start, chase, vent)
    flushed = advance(start, purge, vent * boost)
    final = advance(flushed, sealed, 0)
    return (
        (
            "For tracer three, switch on first-order resuspension from all deposited "
            "inventory immediately at duration_s. Each return is to well-mixed air and "
            "redeposition remains possible. Initial walls were clean. Deposition "
            "coefficients stay fixed. With original flow, the wall to airborne number "
            "ratio after another chase_s seconds is wall_air_ratio. Infer the constant "
            "return rate return_s_inv (s⁻¹). In a separate repeat from the switch, "
            "multiply original flow by purge_factor for purge_s seconds, then seal "
            "for sealed_s seconds, keeping resuspension active. Report airborne fraction "
            "at sealing air_at_seal and final airborne and cumulatively vented fractions "
            "air_final and vented_final, all relative to original injection. Check the "
            "wall inventory by number closure."
        ),
        {
            "chase_s": chase,
            "wall_air_ratio": surface / air,
            "purge_factor": boost,
            "purge_s": purge,
            "sealed_s": sealed,
        },
        {
            "return_s_inv": k,
            "air_at_seal": flushed[0],
            "air_final": final[0],
            "vented_final": final[2],
        },
    )


def _activation(u, x, a):
    f = a["fraction_a"]
    ka, kb = x["kappa_a"], x["kappa_b"]
    mixed = f * ka + (1 - f) * kb
    kelvin = x["kelvin_diameter_m"]
    width = log(x["geometric_sd"])

    def cutoff(k, ss):
        # Eliminate dry diameter at the stationary point; g is wet/dry.
        def critical_log(g):
            q = g**3 - 1
            return 3 * k * g**3 / (q * (q + k)) - np.log1p(k / q)

        g = brentq(lambda g: critical_log(g) - np.log1p(ss), 1.001, 1000)
        q = g**3 - 1
        return kelvin * q * (q + k) / (3 * k * g**4)

    external = u(0.25, 0.8)
    weights = np.array([1 - external, external * f, external * (1 - f)])
    median = x["median_dry_m"]
    setting = x["supersaturation_fraction"]
    # Gate the counter between the pure A and mixed cutoffs to isolate A.
    lower = cutoff(ka, setting)
    gate = lower + u(0.35, 0.8) * (a["cutoff_m"] - lower)
    signal = weights[1] * (
        ndtr(log(gate / median) / width) - ndtr(log(lower / median) / width)
    )
    shifted, target = u(0.7, 1.4) * median, u(0.45, 0.75)

    def tails(ss, moment):
        cuts = np.array([cutoff(k, ss) for k in (mixed, ka, kb)])
        return ndtr(np.log(shifted / cuts) / width + moment * width)

    required = brentq(lambda ss: weights @ tails(ss, 0) - target, 1e-5, 0.1)
    volumes = weights * tails(required, 3)
    return (
        (
            "A new sample combines the two original populations in unknown proportions "
            "by number. Within each population preserve its composition and size law. "
            "At the original setting, gated_active is the fraction of ALL particles "
            "that activate and have dry diameter below gate_m (m). Infer the external "
            "population share external_share. Now replace every component's median dry "
            "diameter by new_median_m (m), preserving widths and number shares. Without "
            "the gate find fractional supersaturation required_ss for activated number "
            "fraction target_active. Report the fraction of total dry volume activated "
            "active_volume and A's share of that activated dry volume active_a_share. "
            "Check ungated activation at the original setting by combining the two base "
            "fractions and by integrating the three composition classes separately."
        ),
        {
            "gate_m": gate,
            "gated_active": signal,
            "new_median_m": shifted,
            "target_active": target,
        },
        {
            "external_share": external,
            "required_ss": required,
            "active_volume": volumes.sum(),
            "active_a_share": (volumes[0] * f + volumes[1]) / volumes.sum(),
        },
    )


def _pulse(u, x, a):
    mass = np.multiply(x["numbers_m3"][1:], x["initial_kg_each"][1:])
    mass += [a["fine_gain_kg_m3"], a["coarse_gain_kg_m3"]]
    step = u(100, 250)
    rates = np.array([u(0.004, 0.008), u(0.0005, 0.002)])
    observed = np.exp(-np.outer([step, 2 * step], rates)) @ mass
    factors = [u(1.3, 2), u(2, 3)]
    new_rates = rates * factors
    target = u(0.45, 0.75)
    stop = brentq(
        lambda t: mass @ np.exp(-new_rates * t) / mass.sum() - (1 - target),
        0,
        5000,
    )
    loss = mass * -np.expm1(-new_rates * stop)
    return (
        (
            "Isolate both receiver modes immediately after the pulse. Under clean sweep "
            "all transferable mass on each mode evaporates by first-order kinetics "
            "with constant mode-specific rates, fine faster than coarse. No reuptake. "
            "Only combined remaining mass concentrations remaining_kg_m3 (kg/m³ of "
            "original air) at interval_s and twice interval_s (s) are resolved. "
            "Infer fine_s_inv and coarse_s_inv (s⁻¹). In a fresh sweep from the same "
            "post-pulse state, multiply those rates by heat_factors in receiver order. "
            "Find time stop_s (s) to strip target_removed of total receiver inventory, "
            "and the fine contribution to collected vapor fine_vapor_share as a "
            "fraction. Check both observation times and close the mass balance."
        ),
        {
            "interval_s": step,
            "remaining_kg_m3": observed.tolist(),
            "heat_factors": factors,
            "target_removed": target,
        },
        {
            "fine_s_inv": rates[0],
            "coarse_s_inv": rates[1],
            "stop_s": stop,
            "fine_vapor_share": loss[0] / loss.sum(),
        },
    )


def _survival(u, x, a):
    diam = np.array(x["diameter_m"])
    growth = np.array(x["nominal_growth_m_s"]) * a["growth_multiplier"]
    sink = np.array(x["sink_s_inv"])
    onset = u(4.5e-9, 6.5e-9)
    extra = u(0.0001, 0.00035)
    cost = u(0.35, 0.65)
    budget = u(1.2, 1.9)

    def segment(values, i, start):
        # Integrate a power law over a partial or complete size interval.
        left, right = diam[i : i + 2]
        power = 1 + log(values[i + 1] / values[i]) / log(right / left)
        return (
            values[i]
            * left
            * (start / left) ** power
            * log(right / start)
            * exprel(power * log(right / start))
        )

    transit = segment(1 / growth, 2, onset)
    last = segment(1 / growth, 3, diam[3])
    h1 = -log(a["survival_intermediate"])
    h2 = segment(sink / growth, 2, diam[2]) + extra * transit
    h3 = segment(sink / growth, 3, diam[3]) + extra * last
    flux7 = x["entry_flux_m3_s"] * exp(-h1 - h2)
    # Lagrange optimum under a linear budget for the two growth multipliers.
    ratio = sqrt(h1 * (1 - cost) / ((h2 + h3) * cost))
    late = budget / (cost * ratio + 1 - cost)
    early = late * ratio
    return (
        (
            "A repeat at the original inferred growth has an extra constant first-order "
            "sink starting strictly between 4e-9 and 7e-9 m and continuing to exit. "
            "Use separate power-law interpolation for original sink and growth, with "
            "a sharp step for the added sink. Given repeat fluxes flux7_m3_s and "
            "flux12_m3_s at 7e-9 and 12e-9 m (particles per m³ per s), same entry, infer "
            "onset_m (diameter in m) and extra_s_inv (s⁻¹). With both sinks fixed, "
            "redistribute vapor supply by applying positive factors before_factor and "
            "after_factor to true growth below and above 4e-9 m. Their weighted mean "
            "must equal budget, with early_weight on the first factor and the remaining "
            "weight on the second. Report the maximizing factors and resulting maximum "
            "exit flux best_m3_s (per m³ per s). Check against uniform allocation."
        ),
        {
            "flux7_m3_s": flux7,
            "flux12_m3_s": flux7 * exp(-h3),
            "budget": budget,
            "early_weight": cost,
        },
        {
            "onset_m": onset,
            "extra_s_inv": extra,
            "before_factor": early,
            "after_factor": late,
            "best_m3_s": x["entry_flux_m3_s"] * exp(-h1 / early - (h2 + h3) / late),
        },
    )


def _fallout(u, x, a):
    rho = a["density_kg_m3"]
    mu, air = x["viscosity_Pa_s"], x["air_kg_m3"]
    median, width = x["median_radius_m"], log(x["geometric_sd"])
    lo, hi = 1e-5, 1.5e-4
    height, wind = u(0.8, 1.1) * x["height_m"], u(0.06, 0.15)
    times = [9.0, 16.0]
    boost, duration = u(1.2, 1.8), u(8, 14)

    def balance(r, v):
        re = 2 * r * air * v / mu
        return 2 * rho * 9.80665 * r**2 / (9 * mu) - v * (1 + 0.15 * re**0.687)

    def critical(v):
        return brentq(balance, lo, hi, args=(v,), xtol=1e-18)

    def z(r):
        return log(r / median) / width

    def mass_tail(r):
        return ndtr(3 * width - z(r))

    observed = [
        (mass_tail(critical(wind + height / t)) - mass_tail(hi))
        / (mass_tail(lo) - mass_tail(hi))
        for t in times
    ]

    def reach(y):
        r = median * exp(y * width)
        speed = brentq(lambda v: balance(r, v), 0, 15)
        return (speed - boost * wind) * duration / height

    # In the intervened run only a band of radii reaches from partial heights.
    bottom = z(critical(boost * wind))
    top = z(critical(boost * wind + height / duration))

    def deposited(order):
        shift = order * width
        partial = quad(
            lambda y: reach(y) * exp(-0.5 * (y - shift) ** 2) / sqrt(2 * pi),
            bottom,
            top,
        )[0]
        return (partial + ndtr(shift - top) - ndtr(shift - z(hi))) / (
            ndtr(shift - z(lo)) - ndtr(shift - z(hi))
        )

    return (
        (
            "Repeat the sheet release at an unknown common height with constant upward "
            "air velocity. Use the same truncated distribution and instantaneous terminal "
            "speed relative to air, no other losses or boundaries above the floor. "
            "Cumulative deposited mass fractions sheet_fractions correspond to times_s "
            "(s). Infer launch_m (height in m) and updraft_m_s (m/s). Now distribute "
            "initial heights uniformly from the floor to launch_m independently of "
            "size and multiply updraft by wind_factor. Predict number_deposited and "
            "mass_deposited, fractions of initial number and mass reaching the floor "
            "within run_s seconds. Check the two inferred sheet cutoff speeds and "
            "explain the ordering of the new fractions."
        ),
        {
            "sheet_fractions": observed,
            "times_s": times,
            "wind_factor": boost,
            "run_s": duration,
        },
        {
            "launch_m": height,
            "updraft_m_s": wind,
            "number_deposited": deposited(0),
            "mass_deposited": deposited(3),
        },
    )


def _mixing(u, x, a):
    r = np.array(x["radii_m"])
    n = np.array(x["numbers_m3"])
    scale = n @ r**3
    core = n * r**3 / scale
    area = n * r**2 / (n @ r**2)
    dose = x["coating_to_core_mass"]
    split = u(0.2, 0.85)
    coating = dose * (split * area + (1 - split) * core)

    def index(coat, diversity):
        total = core + coat
        entropy = (
            total @ np.log(total)
            - core @ np.log(core)
            - coat @ np.log(np.where(coat > 0, coat, 1))
        ) / total.sum()
        return expm1(entropy) / (diversity - 1)

    outer = r * np.cbrt(1 + coating / core)
    retained = u(0.22, 0.58)

    def remaining(depth):
        return n * (np.maximum(outer - depth, r) ** 3 - r**3) / scale

    depth = brentq(
        lambda h: remaining(h).sum() - dose * retained,
        0,
        max(outer - r),
        xtol=1e-20,
    )
    left = remaining(depth)
    fractions = np.append(core, left.sum()) / (1 + left.sum())
    diversity = exp(-fractions @ np.log(fractions))
    return (
        (
            "A third preparation divides the same dose between the initial-area and "
            "core-mass rules, adding their allocations on each particle. Infer the dose "
            "fraction area_share assigned by area from the measured mixing index "
            "hybrid_index. Coating has core density and forms concentric shells with "
            "additive volumes. Etching now removes a common radial depth, stopping at "
            "each bare core, until the fraction retained of total coating remains. "
            "Find etch_m (depth in m), coarse_retained (remaining fraction of the "
            "largest mode's own initial coating), new bulk diversity etched_diversity "
            "and mixing index etched_index. "
            "Check coating conservation and identify any fully stripped modes."
        ),
        {"hybrid_index": index(coating, a["bulk_diversity"]), "retained": retained},
        {
            "area_share": split,
            "etch_m": depth,
            "coarse_retained": left[-1] / coating[-1],
            "etched_diversity": diversity,
            "etched_index": index(left, diversity),
        },
    )


def _optics(u, x, a):
    r = np.array(x["radii_m"])
    m = complex(x["index_real"], x["index_imag"])
    spectra = np.array(
        [[_sphere(size, wave, m) for size in r] for wave in x["wavelengths_m"]]
    )
    ext, sca = spectra.transpose(2, 0, 1)
    numbers = np.array([a["fine_m3"], a["coarse_m3"]])
    # The measured coefficients resolve the two transmissions in a linear fit.
    size, leak = u(125e-9, 160e-9), u(0.1, 0.3)
    transmission = leak + (1 - leak) / (1 + (r / size) ** 2)
    design = ext * numbers
    observed, (fine, coarse) = _noisy_fit(
        u, design, transmission, relative_noise=0.002, max_shift=0.003
    )
    ratio = (1 - fine) / (1 - coarse)
    cut = sqrt((1 - ratio) / (ratio / r[0] ** 2 - 1 / r[1] ** 2))
    bypass = 1 - (1 - coarse) * (1 + (cut / r[1]) ** 2)
    change = u(0.6, 0.85)
    downstream = numbers * [fine, coarse] / (1 + (r / (cut * change)) ** 2)
    return (
        (
            "An impactor has an unknown size-independent bypass fraction bypass. "
            "The bypass transmits everything. In the treated stream the odds of "
            "capture versus transmission grow as radius squared, with equal odds at "
            "radius half_m (m). Recombine both streams. Estimate bypass and half_m "
            "by unweighted least squares on noisy downstream extinction coefficients "
            "filtered_m_inv (m⁻¹, all three wavelengths in original order). Add a "
            "second stage in series with zero bypass and equal-odds radius scaled by "
            "cut_factor relative to the fitted first stage. For the final aerosol "
            "report third-wavelength absorption absorb_m_inv (m⁻¹), single-scattering "
            "albedo final_albedo and surviving total particle volume fraction volume_left "
            "relative to upstream. Check spectral residuals and extinction closure."
        ),
        {"filtered_m_inv": observed.tolist(), "cut_factor": change},
        {
            "bypass": bypass,
            "half_m": cut,
            "absorb_m_inv": (ext[2] - sca[2]) @ downstream,
            "final_albedo": (sca[2] @ downstream) / (ext[2] @ downstream),
            "volume_left": (downstream @ r**3) / (numbers @ r**3),
        },
    )


def _equilibrium(u, x, a):
    dry, n, rho = x["dry_radius_m"], x["number_m3"], x["density_kg_m3"]
    mv, mc = x["vapor_kg_mol"], x["core_kg_mol"]
    temp = x["temperature_K"]
    enthalpy = u(40000, 80000)
    hot, cold = temp + u(5, 12), temp - u(4, 8)
    removed, increase = u(0.4, 0.7), u(1.5, 3)
    total = x["volatile_kg_m3"] - removed * a["gas_kg_m3"]

    def partition(t, count):
        pressure = x["pure_pressure_Pa"] * exp(enthalpy / _R * (1 / temp - 1 / t))
        core = 4 * pi / 3 * dry**3 * count * rho
        length = 2 * x["tension_N_m"] * mv / (rho * _R * t)

        def radius(f):
            return dry * (1 + total * f / core) ** (1 / 3)

        def balance(f):
            activity = total * f / (total * f + core * mv / mc)
            vapor = total * (1 - f) * _R * t / mv
            return vapor - pressure * activity * exp(length / radius(f))

        f = brentq(balance, 0, 1, xtol=1e-15)
        return radius(f), total * (1 - f)

    measured, hot_gas = partition(hot, n)
    final, cold_gas = partition(cold, n * increase)
    return (
        (
            "Start at the curved equilibrium. Instantly scrub fraction scrubbed of "
            "only the gas-phase volatile, then seal at constant volume and equilibrate "
            "at hot_K (K). From measured wet radius observed_m (m) infer molar "
            "vaporization enthalpy latent_J_mol (J/mol) using Clausius–Clapeyron with "
            "constant enthalpy, ideal vapor and negligible liquid molar volume in that "
            "relation. Keep liquid density and surface tension fixed. Introduce dry "
            "identical cores to multiply total number by seed_factor and equilibrate "
            "at cold_K (K), with all cores sharing one wet radius. Report final radius "
            "cold_m (m), final gas cold_kg_m3 (kg/m³) and latent heat released per m³ "
            "heat_J_m3 (J/m³) by net condensation since the hot state. Check volatile "
            "inventory at both temperatures."
        ),
        {
            "scrubbed": removed,
            "hot_K": hot,
            "observed_m": measured,
            "seed_factor": increase,
            "cold_K": cold,
        },
        {
            "latent_J_mol": enthalpy,
            "cold_m": final,
            "cold_kg_m3": cold_gas,
            "heat_J_m3": (hot_gas - cold_gas) * enthalpy / mv,
        },
    )


def _charge(u, x, a):
    positive, negative = a["positive_fraction"], a["negative_fraction"]
    initial = np.array([positive, 1 - positive - negative, negative])
    # Recover the kinetic factors from the calibrated event shares.
    attract = a["negative_event_fraction"] * a["kinetic_ratio"] / negative
    plus = np.array([exp(1 - attract), 1.0, attract])
    minus = plus[::-1]
    first, second = u(0.3, 0.75), u(0.15, 0.5)
    baseline = initial * np.exp(-first * plus - second * minus)
    neutralize, multiplier = u(0.35, 0.7), u(1.2, 2.2)
    survivors = initial * np.exp(-first * plus)
    feed = (1 - neutralize) * survivors
    feed[1] += neutralize * survivors.sum()
    final = feed * np.exp(-multiplier * second * minus)
    captured = feed - final
    return (
        (
            "Pass the original test population through +3e then −3e kinetic-limit "
            "collectors. Each stage has an unknown dimensionless exposure (integrated "
            "neutral first-order capture rate). Use independent first-order removal per "
            "charge, undepleted collectors and no charge changes. From combined number "
            "survival pair_survival and positive to negative number ratio outlet_ratio "
            "among survivors infer plus_dose and minus_dose. Repeat with a neutralizer "
            "between stages converting fraction neutralized of each charged class to "
            "neutral without loss, and multiply only the second exposure by dose_factor. "
            "Report overall survival new_survival, neutral fraction of final survivors "
            "neutral_out and positive share of second-stage captures positive_caught. "
            "Check the first run's charge-specific survival and total number closure."
        ),
        {
            "pair_survival": baseline.sum(),
            "outlet_ratio": baseline[0] / baseline[2],
            "neutralized": neutralize,
            "dose_factor": multiplier,
        },
        {
            "plus_dose": first,
            "minus_dose": second,
            "new_survival": final.sum(),
            "neutral_out": final[1] / final.sum(),
            "positive_caught": captured[0] / captured.sum(),
        },
    )


_EXPERIMENTS = (
    _collisions,
    _chamber,
    _activation,
    _pulse,
    _survival,
    _fallout,
    _mixing,
    _optics,
    _equilibrium,
    _charge,
)


def extend(
    index: int, seed: int, inputs: dict, answers: dict
) -> tuple[str, dict, dict[str, float]]:
    """Return a follow-up prompt, nested observations and flat additional targets."""
    if not 0 <= index < len(_EXPERIMENTS):
        raise IndexError(index)
    uniform = random.Random(f"followup:{index}:{seed}").uniform
    question, observations, targets = _EXPERIMENTS[index](uniform, inputs, answers)
    return question, observations, {key: float(value) for key, value in targets.items()}
