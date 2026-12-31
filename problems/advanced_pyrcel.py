"""Inverse experiments and out-of-sample predictions for the parcel problems."""

from math import exp, expm1, log, pi, sqrt
from random import Random
from statistics import NormalDist

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from .pyrcel import _CP, _G, _L, _RD, _RHO, _RV, _kelvin, _resistance, _sat

_NORMAL = NormalDist()


def _root(f, lo, hi):
    # Resolve SI radii and growth coefficients well below an absolute 1e-12.
    return brentq(f, lo, hi, xtol=1e-30, rtol=1e-13)


def _fit(rows, values):
    return np.linalg.lstsq(rows, values, rcond=None)[0]


def _fog(d, a, rng):
    question = (
        "Some equilibrium liquid drains without heat exchange. Mix the remainder "
        "at P_Pa with liquid-free air at warm_K of unknown common RH. For each "
        "entrained dry-air mass fraction x, evaporating the whole sample in a "
        "separate analyzer gives noisy total_kg_kg (kg total water/kg dry air). "
        "Fit by equal-weight least squares in these readings. Report drained_fraction "
        "of original liquid and entrained_RH. In the unheated mixer, find the "
        "minimum x giving complete clearing, clearing_fraction. At half that x "
        "predict half_K and half_liquid_kg_kg after equilibration. Check both "
        "water and enthalpy against the undiluted and entrained streams."
    )
    p, t, warm = d["P_Pa"], a["final_K"], d["warm_K"]
    liquid = a["liquid_kg_kg"]

    def vapor(temp, rh=1.0):
        e = rh * _sat(temp)
        return 0.622 * e / (p - e)

    fog = vapor(t) + liquid * rng.uniform(0.35, 0.8)
    dry = vapor(warm, rng.uniform(0.12, 0.28))
    xs = [0.025, 0.09, 0.18, 0.36, 0.52]
    obs = [(1 - x) * fog + x * dry + rng.uniform(-2e-6, 2e-6) for x in xs]
    fog, dry = _fit([[1 - x, x] for x in xs], obs)
    remnant = fog - vapor(t)

    def temperature(x, water):
        return (1 - x) * t + x * warm + _L / _CP * (water - (1 - x) * remnant)

    def residual(x, water):
        return vapor(temperature(x, water)) + water - ((1 - x) * fog + x * dry)

    clear = _root(lambda x: residual(x, 0), 0, 1)
    half = _root(lambda w: residual(clear / 2, w), 0, remnant)
    return (
        question,
        {"x": xs, "total_kg_kg": obs},
        {
            "drained_fraction": 1 - remnant / liquid,
            "entrained_RH": p * dry / (0.622 + dry) / _sat(warm),
            "clearing_fraction": clear,
            "half_K": temperature(clear / 2, half),
            "half_liquid_kg_kg": half,
        },
    )


def _pulses(d, a, rng):
    question = (
        "In a pulse chamber the rate of change of half the squared wet radius "
        "equals the instantaneous fractional supersaturation excess over the "
        "full equilibrium curve times a growth coefficient. Its reciprocal "
        "is affine in inverse wet radius, with continuum limit 1/G_inf and "
        "twice that resistance at radius length_m. Each trial starts at stable_m. "
        "At constant pulse_factor times S, time_s is the exact time to add the "
        "listed fraction of water_kg in mass_fraction (paired arrays). Recover "
        "G_inf in m²/s and length_m. Repeat trial 0 up to its endpoint, relax at "
        "the original S for gap_s seconds, then apply trial 1's forcing. Return "
        "restart_m after relaxation and finish_s from restart to unstable_m. "
        "As a control report uninterrupted_s to unstable_m at trial 1's forcing "
        "from stable_m. Check the split trajectory against that control."
    )
    lo, hi = a["stable_m"], a["unstable_m"]
    dry, k, kelvin = d["dry_m"], d["kappa"], _kelvin(d["T_K"])

    def basis(x, y, factor):
        def inverse_drive(r):
            water = r**3 - dry**3
            return 1 / (
                1 + factor * d["S"] - exp(kelvin / r) * water / (water + k * dry**3)
            )

        return np.array(
            [
                quad(lambda r: r * inverse_drive(r), x, y, epsabs=1e-26)[0],
                lo * quad(inverse_drive, x, y, epsabs=1e-19)[0],
            ]
        )

    factors = [rng.uniform(2.7, 3.2), rng.uniform(2.2, 2.55)]
    fractions = [rng.uniform(0.18, 0.32), rng.uniform(0.68, 0.88)]
    ends = [(lo**3 + f * (hi**3 - lo**3)) ** (1 / 3) for f in fractions]
    design = np.array([basis(lo, r, s) for r, s in zip(ends, factors)])
    times = design @ (
        np.array([1, rng.uniform(0.3, 1.7)]) / rng.uniform(6e-11, 1.5e-10)
    )
    coeff = np.linalg.solve(design, times)
    gap = times[0] * rng.uniform(0.3, 0.8)
    restart = _root(
        lambda r: basis(ends[0], r, 1) @ coeff - gap,
        lo + 1e-4 * (ends[0] - lo),
        ends[0],
    )
    return (
        question,
        {
            "pulse_factor": factors,
            "mass_fraction": fractions,
            "time_s": times.tolist(),
            "gap_s": float(gap),
        },
        {
            "G_inf": 1 / coeff[0],
            "length_m": lo * coeff[1] / coeff[0],
            "restart_m": restart,
            "finish_s": basis(restart, hi, factors[1]) @ coeff,
            "uninterrupted_s": basis(lo, hi, factors[1]) @ coeff,
        },
    )


def _impactor(d, a, rng):
    question = (
        "A faulty line sends a size-independent fraction through a bypass around "
        "the impactor. After recombination a size-independent fraction survives "
        "tube losses. At cutoff_m, transmission gives noisy downstream/upstream "
        "ratios of raw radius moments with exponents listed in orders. Fit "
        "bypass_fraction and tube_survival by unweighted least squares on ratios. "
        "Choose the largest new cutoff safe_m keeping downstream mass at most "
        "mass_limit times upstream mass for BOTH the original mixture and a "
        "second inlet with only mode 1's number multiplied by coarse_factor "
        "(zero-based). For the original inlet at safe_m return line_m3 (number "
        "per m³) and line_effective_m (third/second moment). Check both mass "
        "constraints including bypass and losses."
    )
    modes = list(zip(d["median_m"], d["gsd"], d["N_m3"]))

    def moment(j, cut=float("inf"), coarse=1.0):
        return sum(
            n
            * (coarse if i else 1)
            * mu**j
            * exp(0.5 * (j * log(g)) ** 2)
            * _NORMAL.cdf(log(cut / mu) / log(g) - j * log(g))
            for i, (mu, g, n) in enumerate(modes)
        )

    total3 = moment(3)
    passed = [
        a["passed_m3"],
        moment(1, a["cutoff_m"]),
        d["mass_pass"] * total3 / a["effective_m"],
        d["mass_pass"] * total3,
    ]
    design = [[1, m / moment(j)] for j, m in enumerate(passed)]
    leak, tube = rng.uniform(0.04, 0.16), rng.uniform(0.76, 0.94)
    obs = [
        tube * (leak + (1 - leak) * f) + rng.uniform(-0.001, 0.001) for _, f in design
    ]
    bypass, sharp = _fit(design, obs)
    limit = rng.uniform(0.25, 0.5)
    coarse = rng.choice([0.48, 1.95])

    def output(j, cut, factor=1.0):
        return bypass * moment(j, coarse=factor) + sharp * moment(j, cut, factor)

    def limiting_cut(f):
        total = moment(3, coarse=f)
        return _root(lambda r: output(3, r, f) / total - limit, 1e-10, 1e-5)

    safe = min(limiting_cut(1.0), limiting_cut(coarse))
    return (
        question,
        {
            "orders": list(range(4)),
            "transmission": obs,
            "mass_limit": limit,
            "coarse_factor": coarse,
        },
        {
            "bypass_fraction": bypass / (bypass + sharp),
            "tube_survival": bypass + sharp,
            "safe_m": safe,
            "line_m3": output(0, safe),
            "line_effective_m": output(3, safe) / output(2, safe),
        },
    )


def _film(d, a, rng):
    question = (
        "A surface film switches accommodation abruptly from accom to a smaller "
        "constant film_accom at an unknown switch_m between initial_m and gate_m. "
        "From initial_m the observed elapsed time to gate_m is gate_s seconds. "
        "The elapsed time to final_m exceeds growth_s by delay_s seconds. "
        "Recover switch_m and film_accom using full transport and curvature. "
        "In a fresh run at reduced_P_Pa (Pa), unchanged T_K and S, update air "
        "density and diffusivity and keep the film law. For a duration growth_s "
        "from initial_m predict reached_m and added_kg of water. As an independent "
        "timing check return control_s to final_m at original pressure and twice S "
        "with film, recomputing air density."
    )
    t, p, s, start, end, ac = (
        d[key] for key in ("T_K", "P_Pa", "S", "initial_m", "final_m", "accom")
    )
    kelvin = _kelvin(t)

    def elapsed(x, y, accom, pressure=p, level=s):
        rho = pressure / (
            _RD * t * (1 + 0.61 * 0.622 * (1 + level) * _sat(t) / pressure)
        )
        return quad(
            lambda r: (
                r
                * _resistance(t, pressure, r, rho, accom)
                / (level - expm1(kelvin / r))
            ),
            x,
            y,
        )[0]

    switch, gate = (
        start + f * (end - start)
        for f in (rng.uniform(0.2, 0.48), rng.uniform(0.61, 0.8))
    )
    film = ac * rng.uniform(0.28, 0.64)
    gate_time = elapsed(start, switch, ac) + elapsed(switch, gate, film)
    delay = gate_time + elapsed(gate, end, film) - a["growth_s"]
    film = _root(
        lambda c: elapsed(gate, end, c) + gate_time - delay - a["growth_s"],
        0.01 * ac,
        ac,
    )
    switch = _root(
        lambda r: elapsed(start, r, ac) + elapsed(r, gate, film) - gate_time,
        start,
        gate,
    )
    reduced = p * rng.uniform(0.62, 0.84)
    before = elapsed(start, switch, ac, reduced)
    radius = _root(
        lambda r: before + elapsed(switch, r, film, reduced) - a["growth_s"],
        switch,
        3 * end,
    )
    return (
        question,
        {
            "gate_m": gate,
            "gate_s": gate_time,
            "delay_s": delay,
            "reduced_P_Pa": reduced,
        },
        {
            "switch_m": switch,
            "film_accom": film,
            "reached_m": radius,
            "added_kg": 4 * pi * _RHO / 3 * (radius**3 - start**3),
            "control_s": elapsed(start, switch, ac, p, 2 * s)
            + elapsed(switch, end, film, p, 2 * s),
        },
    )


def _scavenging(d, a, rng):
    question = (
        "A separator removes only large-bin droplets. At the original T_K, P_Pa, "
        "S and radii, simultaneous instantaneous tendencies are observed_S_s in "
        "s^-1 and observed_K_s in K/s. Infer the remaining large-bin number "
        "fraction retained and actual vertical speed observed_speed_m_s. Now "
        "restore updraft_m_s with depleted counts and add a humidity controller "
        "that relaxes S toward reservoir_S with time constant exchange_s (s), "
        "acting only on the S equation and adding no heat. At fixed T, "
        "P and radii, adjust only fractional supersaturation, updating vapor and "
        "air densities consistently. Find balanced_S in [S,0.02] giving zero "
        "instantaneous supersaturation tendency and report the corresponding "
        "latent_K_s (latent contribution alone to temperature tendency in K/s) "
        "and large_kg_kg_s (large-bin "
        "liquid tendency per kg dry air). Check the total latent heating against "
        "the two bin fluxes."
    )
    t, p, s = d["T_K"], d["P_Pa"], d["S"]
    es = _sat(t)
    gamma = p * _RV / (_RD * es) + _L**2 / (_CP * _RV * t**2)
    alpha = _G / t * (_L / (_CP * _RV * t) - 1 / _RD)
    bins = list(zip(d["dry_m"], d["wet_m"], d["N_m3"], d["kappa"]))

    def fluxes(level):
        e = (1 + level) * es
        rho = p / (_RD * t * (1 + 0.61 * _RD / _RV * e / (p - e)))
        for dry, r, n, k in bins:
            water = r**3 - dry**3
            drive = 1 + level - exp(_kelvin(t) / r) * water / (water + k * dry**3)
            yield (
                4
                * pi
                * n
                * _RHO
                * r
                * drive
                * _RD
                * t
                / ((p - e) * _resistance(t, p, r, rho, d["accom"]))
            )

    small, large = fluxes(s)
    speed = a["updraft_m_s"] * rng.uniform(0.78, 1.24)
    liquid = small + large * rng.uniform(0.36, 0.78)
    ds = alpha * speed - gamma * liquid
    dt = (_L * liquid - _G * speed) / _CP
    speed, liquid = np.linalg.solve([[alpha, -gamma], [-_G, _L]], [ds, _CP * dt])
    retained = (liquid - small) / large

    reservoir, exchange = rng.uniform(0.004, 0.006), rng.uniform(8, 20)

    def residual(level):
        q0, q1 = fluxes(level)
        return (
            gamma * (q0 + retained * q1 - a["net_kg_kg_s"])
            - (reservoir - level) / exchange
        )

    balanced = _root(residual, s, 0.02)
    small, full = fluxes(balanced)
    return (
        question,
        {
            "observed_S_s": ds,
            "observed_K_s": dt,
            "reservoir_S": reservoir,
            "exchange_s": exchange,
        },
        {
            "retained": retained,
            "observed_speed_m_s": speed,
            "balanced_S": balanced,
            "latent_K_s": _L * (small + retained * full) / _CP,
            "large_kg_kg_s": retained * full,
        },
    )


def _sensor(d, a, rng):
    question = (
        "A sensor initially equilibrated at S_initial follows first-order "
        "relaxation toward true fractional supersaturation with a time "
        "constant lag_s in seconds. At maximum altitude it underreads S_max by "
        "deficit (absolute fractional units). Infer lag_s and predict end_excess "
        "above S_initial at the original return to z=0 as a control. Repeat "
        "from equilibrium "
        "multiplying duration_s by stretch and dividing start_m_s by stretch. "
        "After return keep the parcel stationary at launch conditions. Give the "
        "new sensor peak peak_reading, its time peak_s since launch, and the "
        "total time indicated_s with positive reading, including any tail. "
        "Check the peak against the simultaneous true value."
    )
    t, s, v, end = d["T_K"], d["S_initial"], d["start_m_s"], d["duration_s"]

    def truth(x):
        temp = t - _G / _CP * v * end * x * (1 - x)
        return s + _L / _RV * (1 / temp - 1 / t) + _CP / _RD * log(temp / t)

    # x is elapsed fraction of a flight; tau is also in flight durations.
    def reading(x, tau):
        return (
            s
            + quad(
                lambda u: (truth(u) - s) * exp((u - x) / tau) / tau, 0, x, epsabs=1e-14
            )[0]
        )

    deficit = a["S_max"] - reading(0.5, rng.uniform(0.08, 0.21))
    tau = _root(lambda b: reading(0.5, b) + deficit - a["S_max"], 0.03, 0.4)
    stretch = rng.uniform(0.58, 0.91)
    b = tau / stretch
    peak = _root(lambda x: truth(x) - reading(x, b), 0.5, 1)
    first = _root(lambda x: reading(x, b), 0, peak)
    final = reading(1, b)
    last = (
        1 + b * log((final - s) / (-s))
        if final > 0
        else _root(lambda x: reading(x, b), peak, 1)
    )
    return (
        question,
        {"deficit": deficit, "stretch": stretch},
        {
            "lag_s": end * tau,
            "end_excess": reading(1, tau) - s,
            "peak_reading": truth(peak),
            "peak_s": end * stretch * peak,
            "indicated_s": end * stretch * (last - first),
        },
    )


def _coating(d, a, rng):
    question = (
        "At test_K a size-independent fraction of cores acquires a uniform dry "
        "shell of radial thickness shell_m. Others stay bare. Use volume-weighted "
        "kappa of core and shell and the coated dry radius for activation. Shell "
        "kappa is either 0.08 or 0.8. Fit the hypothesis and coated_fraction "
        "in [0,1] jointly by unweighted least squares on noisy scan_m3 (total "
        "activated per m³ at paired fractional scan_S). Report shell_kappa and "
        "rms_m3 (root mean squared count residual in m^-3) too. Double shell "
        "thickness on just those same cores. At test_K find required_S for "
        "target_fraction of all particles to activate and core_volume_fraction "
        "of original dry core volume then activated. Check by partitioning the "
        "target count between the two populations."
    )
    n, mu, k, h = d["N_m3"], d["median_m"], a["kappa"], log(a["gsd"])
    kelvin = _kelvin(d["test_K"])
    width = rng.uniform(8e-9, 17e-9)
    levels = [d["test_S"], 0.0011, 0.00165, 0.0038]

    def tail(s, thickness, shell, order=0):
        threshold = 4 * kelvin**3 / (27 * s * s)

        def excess(r):
            return k * r**3 + shell * ((r + thickness) ** 3 - r**3) - threshold

        if excess(0) >= 0:
            return 1.0
        r = _root(excess, 0, 2e-5)
        return _NORMAL.cdf(log(mu / r) / h + order * h)

    bare = np.array([a["test_m3"], *[n * tail(s, 0, 0) for s in levels[1:]]])
    offsets = {
        shell: np.array([n * tail(s, width, shell) for s in levels]) - bare
        for shell in (0.08, 0.8)
    }
    obs = bare + rng.uniform(0.34, 0.81) * rng.choice(list(offsets.values()))
    obs += n * np.array([rng.uniform(-0.0002, 0.0002) for _ in levels])

    def fit(shell):
        delta = offsets[shell]
        fraction = np.clip(delta @ (obs - bare) / (delta @ delta), 0, 1)
        return np.sqrt(np.mean((bare + fraction * delta - obs) ** 2)), shell, fraction

    rms, shell, fraction = min(map(fit, offsets))
    target = rng.uniform(0.52, 0.78)

    def activated(s, order=0):
        return (1 - fraction) * tail(s, 0, 0, order) + fraction * tail(
            s, 2 * width, shell, order
        )

    level = _root(lambda s: activated(s) - target, 1e-5, 0.04)
    return (
        question,
        {
            "shell_m": width,
            "scan_S": levels,
            "scan_m3": obs.tolist(),
            "target_fraction": target,
        },
        {
            "shell_kappa": shell,
            "coated_fraction": fraction,
            "rms_m3": rms,
            "required_S": level,
            "core_volume_fraction": activated(level, 3),
        },
    )


def _delayed(d, a, rng):
    question = (
        "Initially count only direct crossings. For each remaining bin model "
        "crossing as irreversible with exponential waiting time at constant S. "
        "The hazard is zero below its critical supersaturation. Above it the "
        "mean wait is the time to close the initial squared wet radius deficit "
        "to critical at a squared-radius growth rate of twice kinetic_m2_s "
        "(m²/s) times the difference between S and that bin's critical S. Freeze "
        "deficits for survivors. Infer kinetic_m2_s from the expected cumulative "
        "count seen_m3 per m³ after hold_s seconds at S_max. As a control give "
        "double_m3 after twice that hold at S_max. Instead, just after hold_s, "
        "step to fractional boost_S. Find extra_s until catch_fraction of all "
        "then uncounted particles have crossed in expectation. Return newcomers_m3 "
        "(expected crossings per m³ by then from bins originally ineligible) "
        "and pending_volume (expected uncounted dry m³ per m³ air). Check the "
        "final count against the original eligible and ineligible inventories."
    )
    dry, wet, n = (np.array(d[key]) for key in ("dry_m", "wet_m", "N_m3"))
    kelvin = _kelvin(d["T_K"])
    critical = np.sqrt(3 * d["kappa"] * dry**3 / kelvin)
    sc = 2 * kelvin / (3 * critical)
    eligible = sc <= d["S_max"]
    pending = np.where(eligible & (wet >= critical), 0, n)
    # Already counted bins have no further transitions.
    deficit = np.where(pending > 0, critical**2 - wet**2, np.inf)

    def survivors(count, g, s, time):
        hazard = 2 * g * np.maximum(s - sc, 0) / deficit
        return count * np.exp(-hazard * time)

    hold = rng.uniform(0.45, 1.2)

    def count(g, time):
        return a["crossed_m3"] + np.sum(
            pending - survivors(pending, g, d["S_max"], time)
        )

    seen = count(rng.uniform(4e-11, 1.2e-10), hold)
    g = _root(lambda x: count(x, hold) - seen, 0, 1e-8)
    left = survivors(pending, g, d["S_max"], hold)
    boost, target = rng.uniform(0.013, 0.017), rng.uniform(0.72, 0.91)

    def after(t):
        return survivors(left, g, boost, t)

    extra = _root(lambda t: after(t).sum() - (1 - target) * left.sum(), 0, 100)
    rest = after(extra)
    return (
        question,
        {
            "seen_m3": float(seen),
            "hold_s": hold,
            "boost_S": boost,
            "catch_fraction": target,
        },
        {
            "kinetic_m2_s": g,
            "double_m3": count(g, 2 * hold),
            "extra_s": extra,
            "newcomers_m3": (n - rest)[~eligible].sum(),
            "pending_volume": 4 * pi / 3 * (rest @ dry**3),
        },
    )


def _pairing(d, a, rng):
    question = (
        "With both modes present a scrubber removes an unknown size-independent "
        "fraction of mode 1 only. At speed_m_s the measured mode 0 displacement "
        "relative to mode 0 alone is loss_ratio times displaced_m3. Infer mode 1's "
        "surviving number fraction survival. Then merge every pair of equal-size "
        "mode 1 survivors into one sphere conserving dry volume, with unchanged "
        "kappa. Leave mode 0 untouched. Predict control_m3, total activated per "
        "m³ after merging at speed_m_s, and control_volume_share, the fraction "
        "of activated dry volume from mode 0 in that run. Find restore_m_s, "
        "the speed restoring "
        "the original mode-0-alone activated number in mode 0 with the merged "
        "competitor present. Return paired_m3 (activated mode 1 per m³) "
        "at that speed. Check peak supersaturation "
        "against the single-mode case."
    )
    t, p, v = d["T_K"], d["P_Pa"], d["speed_m_s"]
    kelvin = _kelvin(t)
    alpha = _G / t * (_L / (_CP * _RV * t) - 1 / _RD)
    gamma = _RV * t / _sat(t) + _RD / _RV * _L**2 / (_CP * t * p)
    resistance = _resistance(t, p, float("inf"), 1, 1)
    h = list(map(log, d["gsd"]))
    n = d["N_m3"]
    sc = [
        sqrt(4 * (kelvin / r) ** 3 / (27 * k))
        for r, k in zip(d["median_m"], d["kappa"])
    ]

    def weight(i, speed, fraction=1, group=1):
        b = sqrt(alpha * speed * resistance)
        zeta = 2 * kelvin * b / 3
        eta = b**3 * group / (2 * pi * _RHO * gamma * n[i] * fraction)
        level = sc[i] / sqrt(group)
        return (
            0.5 * exp(2.5 * h[i] ** 2) * (zeta / eta) ** 1.5
            + (1 + 0.25 * h[i]) * (level**2 / (eta + 3 * zeta)) ** 0.75
        ) / level**2

    def active(i, peak, group=1, order=0):
        return _NORMAL.cdf(
            log(peak * sqrt(group) / sc[i]) / (1.5 * h[i]) + order * h[i]
        )

    clean = 1 / sqrt(weight(0, v))
    baseline = n[0] * active(0, clean)

    def loss(fraction):
        peak = 1 / sqrt(weight(0, v) + weight(1, v, fraction))
        return (baseline - n[0] * active(0, peak)) / a["displaced_m3"]

    ratio = loss(rng.uniform(0.35, 0.87))
    survival = _root(lambda f: loss(f) - ratio, 1e-8, 1)

    def joint(speed):
        return 1 / sqrt(weight(0, speed) + weight(1, speed, survival, 2))

    control = joint(v)
    # Pairing changes the threshold but leaves the surviving third moment intact.
    m3 = [n[i] * r**3 * exp(4.5 * h[i] ** 2) for i, r in enumerate(d["median_m"])]
    fine = m3[0] * active(0, control, order=3)
    paired = survival * m3[1] * active(1, control, 2, 3)
    restore = _root(lambda speed: joint(speed) - clean, v, 100 * v)
    count = survival * n[1] / 2
    return (
        question,
        {"loss_ratio": ratio},
        {
            "survival": survival,
            "control_m3": n[0] * active(0, control) + count * active(1, control, 2),
            "restore_m_s": restore,
            "paired_m3": count * active(1, clean, 2),
            "control_volume_share": fine / (fine + paired),
        },
    )


def _dose(d, a, rng):
    question = (
        "Use the corrected discrete population. Condensate coats each sphere "
        "without changing counts. Either radius or squared radius grows at a "
        "constant common rate until the dose runs out. In a calibration lasting "
        "exposure_s seconds, added_volume is the exact deposited m³ per m³ air "
        "and measured_area_m_inv the noisy final total surface area in m²/m³. "
        "Fit each law to volume exactly and select the smaller absolute area "
        "error. Report power (1 for radius, 2 for squared radius) and the inferred "
        "radial speed reference_m_s at radius 1e-7 m. Start fresh, first removing "
        "the largest two bins without renormalizing. At unchanged rate supply "
        "dose_factor times the calibration volume per m³. Find exhaustion_s "
        "in seconds, final_area_m_inv in m²/m³ and optical_m, the final mean "
        "radius in m weighted by each particle's sixth power of radius. "
        "Check deposited volume against the dose."
    )
    edges = np.geomspace(d["lower_m"], d["upper_m"], d["bins"] + 1)
    density = sum(
        n
        * np.exp(-0.5 * (np.log(edges / mu) / log(g)) ** 2)
        / (edges * log(g) * sqrt(2 * pi))
        for n, mu, g in zip(d["N_m3"], d["median_m"], d["gsd"])
    )
    counts = a["count_factor"] * np.diff(edges) * (density[1:] + density[:-1]) / 2
    radii = a["radius_factor"] * np.sqrt(edges[:-1] * edges[1:])

    def deposition(n, r, p, increment):
        return 4 * pi / 3 * (n @ ((r**p + increment) ** (3 / p) - r**3))

    def solve(n, r, p, dose):
        return _root(lambda x: deposition(n, r, p, x) - dose, 0, (1e-5) ** p)

    exposure = rng.uniform(3, 15)
    power = rng.choice((1, 2))
    added = deposition(
        counts, radii, power, power * 1e-7 ** (power - 1) * rng.uniform(6e-9, 19e-9)
    )
    increments = {p: solve(counts, radii, p, added) for p in (1, 2)}
    areas = {
        p: 4 * pi * (counts @ (radii**p + inc) ** (2 / p))
        for p, inc in increments.items()
    }
    observed = areas[power] + rng.uniform(-0.2, 0.2) * abs(areas[1] - areas[2])
    power = min(areas, key=lambda p: abs(areas[p] - observed))
    rate = increments[power] / exposure
    factor = rng.uniform(0.68, 1.6)
    n, r = counts[:-2], radii[:-2]
    increment = solve(n, r, power, factor * added)
    final = (r**power + increment) ** (1 / power)
    return (
        question,
        {
            "exposure_s": exposure,
            "added_volume": float(added),
            "measured_area_m_inv": float(observed),
            "dose_factor": factor,
        },
        {
            "power": power,
            "reference_m_s": rate / (power * 1e-7 ** (power - 1)),
            "exhaustion_s": increment / rate,
            "final_area_m_inv": 4 * pi * (n @ final**2),
            "optical_m": (n @ final**7) / (n @ final**6),
        },
    )


_EXPERIMENTS = (
    _fog,
    _pulses,
    _impactor,
    _film,
    _scavenging,
    _sensor,
    _coating,
    _delayed,
    _pairing,
    _dose,
)


def extend(
    index: int, seed: int, inputs: dict, answers: dict
) -> tuple[str, dict, dict[str, float]]:
    """Generate a follow-up using an independent random stream for each experiment."""
    if not 0 <= index < len(_EXPERIMENTS):
        raise IndexError(index)
    rng = Random(f"parcel-followup:{index}:{seed}")
    question, data, results = _EXPERIMENTS[index](inputs, answers, rng)
    return question, data, {name: float(x) for name, x in results.items()}
