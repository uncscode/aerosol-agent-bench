"""Particle-resolved inverse problems and predictions for the public cases."""

from math import cbrt, erfc, exp, expm1, log, pi, sqrt
from random import Random
from statistics import NormalDist

from scipy.integrate import quad

from .pypartmc import _R, _diversity, _increasing_root, _volume


def _recoat(rng, x, y):
    dry = _volume(x["dry_m"])
    activity_volume = dry * y["kappa"]
    odds = y["water_kg"] / (1000 * activity_volume)
    rh = odds / (1 + odds)
    oc = x["dry_kg"] * (1 - x["bc_fraction"] - y["salt_fraction"])
    loss = rng.uniform(0.25, 0.85)
    stripped = dry - loss * oc / 1250
    remaining = activity_volume - 0.1 * loss * oc / 1250
    measured = x["dry_kg"] - loss * oc + 1000 * remaining * odds

    next_rh = rh * rng.uniform(0.83, 0.95)
    next_odds = next_rh / (1 - next_rh)
    wet = _volume(x["wet_m"])
    coating = (wet - stripped - next_odds * remaining) / (1 + 0.61 * next_odds)
    water = (wet - stripped - coating) * 1000
    return (
        (
            "Treat the original hydration as equilibrium in an infinite reservoir "
            "under the flat-interface κ water-activity model (no Kelvin effect). "
            "A heater removes only water and some OC. After equilibration back at "
            "the original humidity the total particle mass is recovered_kg (kg). "
            "Infer the original RH fraction (ambient_rh) and fraction of initial OC "
            "lost (oc_loss). At next_rh (fraction), how much pure dry SO4 must be "
            "added to this depleted particle to restore the original wet diameter "
            "(coating_kg in kg)? Return the restored wet density (restored_kg_m3 "
            "in kg/m³). Check the water mass from both activity and volume closure."
        ),
        {"recovered_kg": measured, "next_rh": next_rh},
        {
            "ambient_rh": rh,
            "oc_loss": loss,
            "coating_kg": 1770 * coating,
            "restored_kg_m3": (x["dry_kg"] - loss * oc + 1770 * coating + water) / wet,
        },
    )


def _separator(rng, x, y):
    diam = x["diameter_m"]
    products = [y["triple_m"], cbrt(diam[3] ** 3 + diam[4] ** 3), diam[5]]
    soot = [d**3 * f for d, f in zip(diam, x["bc_volume_fraction"])]
    bc = [sum(soot[:3]), sum(soot[3:5]), soot[5]]
    diffusion, inertia = rng.uniform(0.15, 0.65), rng.uniform(0.18, 0.7)

    def survival(d, a, b):
        ratio = d / x["cut_m"]
        return exp(-a * diffusion / ratio - b * inertia * ratio**2)

    baseline = [survival(d, 1, 1) for d in products]
    scale = rng.uniform(1.4, 2.4)
    changed = [survival(d, 1 / scale, scale) for d in products]
    return (
        (
            "Send many replicas of the three final products through a separator. "
            "Independent Poisson loss processes have integrated hazards inversely "
            "proportional to diameter for diffusion and proportional to diameter "
            "squared for impaction. Two exact measurements give transmitted fractions "
            "of inlet number (number_pass) and inlet surface area (area_pass). Infer "
            "both dimensionless hazards at cut_m (diffusion_hazard, impact_hazard). "
            "Increasing flow by factor flow_factor divides the first hazard and "
            "multiplies the second by that factor. For the same inlet, predict the "
            "fraction of BC mass transmitted (bc_pass) and transmitted surface area "
            "as a fraction of the original six-particle area (net_area). Check both "
            "calibration observables by forward prediction."
        ),
        {
            "number_pass": sum(baseline) / 3,
            "area_pass": sum(d**2 * s for d, s in zip(products, baseline))
            / sum(d**2 for d in products),
            "flow_factor": scale,
        },
        {
            "diffusion_hazard": diffusion,
            "impact_hazard": inertia,
            "bc_pass": sum(m * s for m, s in zip(bc, changed)) / sum(bc),
            "net_area": sum(d**2 * s for d, s in zip(products, changed))
            / sum(d**2 for d in diam),
        },
    )


def _scavenge(rng, x, y):
    rows = [r[:3] for r in x["masses_kg"]]
    totals = [sum(col) for col in zip(*rows)]
    mix = rng.uniform(0.12, 0.68)
    aged = [
        [(1 - mix) * m + mix * sum(r) * t / sum(totals) for m, t in zip(r, totals)]
        for r in rows
    ]
    gain = _diversity(aged)[0] / y["alpha"]
    target = rng.uniform(0.4, 0.78)

    def survivors(exposure):
        return [[m * exp(-exposure * r[2] / sum(r)) for m in r] for r in aged]

    exposure = _increasing_root(
        lambda e: target - sum(r[0] for r in survivors(e)) / totals[0], 0, 200
    )
    final = survivors(exposure)
    return (
        (
            "In a replicate ensemble, each particle exchanges a common fraction of "
            "its dry mass, returning that fraction of every species to a common pool "
            "and receiving equal mass of the bulk mixture in exchange. The three-"
            "species Dα increases by factor alpha_factor. Infer the exchanged "
            "fraction (exchange). Now remove whole aged particles with exponential "
            "survival, with integrated hazard equal to a dimensionless exposure "
            "times each aged particle's dry SO4 mass fraction. Find exposure to "
            "retain fraction bc_target of BC mass. Report exposure, the retained "
            "fraction of sulfate mass (salt_retained) and three-species survivor "
            "χ (survivor_chi), using expected number weights. Check Dγ before and "
            "after exchange and explain why it need not survive particle removal."
        ),
        {"alpha_factor": gain, "bc_target": target},
        {
            "exchange": mix,
            "exposure": exposure,
            "salt_retained": sum(r[2] for r in final) / totals[2],
            "survivor_chi": _diversity(final)[2],
        },
    )


def _remap(rng, x, y):
    volumes = list(map(_volume, x["diameter_m"]))
    initial = x["bc_volume_fraction"]
    lower, upper = rng.uniform(0.2, 0.75), rng.uniform(0.25, 0.85)
    duration = rng.uniform(1.2, 2.6)

    def mean(f, start, end):
        v = volumes[start:end]
        return sum(a * b for a, b in zip(f[start:end], v)) / sum(v)

    pool = y["small_bc_kg"] / (1800 * volumes[0])
    large = mean(initial, 3, 6)
    partial = [
        f + (lower * (pool - f) if i < 3 else upper * (large - f))
        for i, f in enumerate(initial)
    ]
    transferred = 900 * sum(
        v * abs(f - g) for v, f, g in zip(volumes, initial, partial)
    )
    variance = mean([(f - pool) ** 2 for f in partial], 0, 3)
    final = []
    for start, end, fraction in [(0, 4, lower), (4, 6, upper)]:
        center = mean(partial, start, end)
        for i in range(start, end):
            f = center + (partial[i] - center) * (1 - fraction) ** duration
            final.append([1800 * volumes[i] * f, 1250 * volumes[i] * (1 - f)])
    return (
        (
            "Restart from the original particles. In each bin, BC volume fractions "
            "relax exponentially toward that bin's pooled value at a bin-specific "
            "constant rate, preserving individual volumes. After one pass the total "
            "BC moved is transfer_kg (kg, same definition) and the smaller bin has "
            "volume-weighted population variance lower_variance in BC volume fraction. "
            "Infer the fractions of the gap closed (lower_progress, upper_progress). "
            "Continue from that state with the boundary shifted to 130e-9 m. "
            "Recompute pooled values and apply the rates of the newly assigned "
            "lower and upper bins for time_factor times the first duration. Report "
            "final χ (remapped_chi) and BC mass of the particle that changed bins "
            "(crossing_bc_kg in kg). Verify species mass conservation in both passes."
        ),
        {
            "transfer_kg": transferred,
            "lower_variance": variance,
            "time_factor": duration,
        },
        {
            "lower_progress": lower,
            "upper_progress": upper,
            "remapped_chi": _diversity(final)[2],
            "crossing_bc_kg": final[3][0],
        },
    )


def _chamber(rng, x, y):
    number = rng.uniform(2e15, 9e15)
    saturation = (
        611.2 * exp(5420 * (1 / 273.15 - 1 / x["temp_K"])) * 0.018 / (_R * x["temp_K"])
    )
    dry = x["dry_m"]
    added = dry * rng.uniform(1.25, 1.85)
    ratio = rng.uniform(0.5, 1.6)
    dose = saturation * (x["rh_high"] - x["rh_low"]) + number * y["gain_kg"]
    k = 0.1 + 0.51 * x["salt_volume_fraction"]
    kelvin = 4 * 0.073 * 0.018 / (1000 * _R * x["temp_K"])

    def water(d, rh):
        fraction = _increasing_root(
            lambda v: v / (v + k) * exp(kelvin / (d * cbrt(1 + v))) - rh,
            0,
            k * rh / (1 - rh),
        )
        return 1000 * _volume(d) * fraction

    total = saturation * x["rh_high"] + number * 1000 * (
        _volume(y["wet_m"]) - _volume(dry)
    )
    final = _increasing_root(
        lambda r: (
            saturation * r + number * (water(dry, r) + ratio * water(added, r)) - total
        ),
        0,
        x["rh_high"],
    )
    return (
        (
            "In a fixed-volume isothermal box of identical seeds it takes dose_kg_m3 "
            "kg/m³ of added water to go between the two equilibria from low to high. "
            "Use saturation_kg_m3 (kg/m³) as the prescribed saturated vapor density "
            "and ideal vapor. Infer seed concentration (seed_m3 in m⁻³). At high RH, "
            "seal the box and add initially dry seeds of diameter added_m (m), same "
            "composition, at added_ratio times that concentration, without displacing "
            "gas. Neglect wall sinks. Find the common equilibrium RH fraction (box_rh), "
            "wet diameter of the added seeds (added_wet_m in m), and fraction of "
            "their liquid water supplied by net evaporation from the original seeds "
            "(donor_share). Check total water including vapor."
        ),
        {
            "dose_kg_m3": dose,
            "saturation_kg_m3": saturation,
            "added_m": added,
            "added_ratio": ratio,
        },
        {
            "seed_m3": number,
            "box_rh": final,
            "added_wet_m": cbrt(added**3 + 6 * water(added, final) / (1000 * pi)),
            "donor_share": (water(dry, x["rh_high"]) - water(dry, final))
            / (ratio * water(added, final)),
        },
    )


def _variable_activation(rng, x, y):
    sigma = log(x["gsd"])
    bias = rng.uniform(0.92, 1.34)
    scatter = rng.uniform(0.18, 0.45)
    offset = log(x["median_m"] / (bias * y["threshold_m"]))
    width = sqrt(sigma**2 + scatter**2)
    cut = x["median_m"] * rng.uniform(0.75, 1.25)
    zcut = log(cut / x["median_m"]) / sigma
    normal = NormalDist()

    def selected(moment):
        # Weighting a lognormal by D**moment shifts its log mean.
        shift = moment * sigma
        active, _ = quad(
            lambda z: (
                normal.pdf(z - shift) * normal.cdf((offset + sigma * z) / scatter)
            ),
            zcut,
            14,
            epsabs=1e-13,
        )
        return active / normal.cdf(shift - zcut)

    return (
        (
            "Across many parcels with identical aerosol, varying peak saturation "
            "makes the critical dry threshold lognormal, independent of dry particle "
            "diameter. Particles activate above the local threshold. Pooled activated "
            "fractions are observed by number (number_active) and by initial dry mass "
            "(mass_active). Infer the threshold median divided by the nominal "
            "threshold_m (threshold_bias) and the standard deviation of its natural "
            "log (log_scatter). Now remove particles below cut_m (dry diameter in m) "
            "before exposure, leaving parcel conditions unchanged. Predict activated "
            "fractions of the retained population by number (selected_number) and dry "
            "mass (selected_mass). Check the unfiltered limit with a constant nominal "
            "threshold against active_fraction."
        ),
        {
            "number_active": normal.cdf(offset / width),
            "mass_active": normal.cdf((offset + 3 * sigma**2) / width),
            "cut_m": cut,
        },
        {
            "threshold_bias": bias,
            "log_scatter": scatter,
            "selected_number": selected(0),
            "selected_mass": selected(3),
        },
    )


def _evaporation(rng, x, y):
    modes = list(
        zip(x["medians_m"], map(log, x["gsd"]), [y["first_m3"], y["second_m3"]])
    )
    rate = rng.uniform(1.5e-15, 4e-15)
    time = rng.uniform(1.2, 2.5)
    delay = rng.uniform(0.35, 0.85)

    def above(d, t):
        start = sqrt(d**2 + rate * t)
        return sum(n * 0.5 * erfc(log(start / m) / (sqrt(2) * s)) for m, s, n in modes)

    mass = 0.0
    loss = rate * delay
    for m, s, n in modes:
        start = log(sqrt(loss) / m) / s
        moment, _ = quad(
            lambda z, s=s, m=m: (
                max(0, exp(2 * s * z) - loss / m**2) ** 1.5 * exp(-(z**2) / 2)
            ),
            start,
            14,
            epsabs=1e-12,
        )
        mass += 1250 * n * _volume(m) * moment / sqrt(2 * pi)
    return (
        (
            "Use the inferred continuous untruncated modes for a heated tube, with "
            "no midpoint approximation. Every squared diameter decreases at the "
            "same constant rate until the particle disappears. Only surviving number "
            "concentration (survivors_m3 in m⁻³) is measured after residence_s (s). "
            "Infer the positive loss rate (rate_m2_s in m²/s). For a fresh sample at "
            "short_s (s) predict the surviving OC mass concentration (residue_kg_m3 "
            "in kg/m³), the concentration ending between 70e-9 and 140e-9 m "
            "(band_m3 in m⁻³), and fraction of initial number completely evaporated "
            "(vanished). Check number closure including both tails and extinct particles."
        ),
        {"residence_s": time, "survivors_m3": above(0, time), "short_s": delay},
        {
            "rate_m2_s": rate,
            "residue_kg_m3": mass,
            "band_m3": above(70e-9, delay) - above(140e-9, delay),
            "vanished": 1 - above(0, delay) / (y["first_m3"] + y["second_m3"]),
        },
    )


def _coarse_tail(rng, x, y):
    m, s, n = x["median_m"], log(x["gsd"]), x["number_m3"]
    bc = x["bc_mass_fraction"]
    rho = 1 / (bc / 1800 + (1 - bc) / 1250)
    median = rng.uniform(0.65e-6, 1.4e-6)
    gsd = rng.uniform(1.3, 1.65)
    spread = log(gsd)
    number = n * rng.uniform(0.012, 0.034)
    primary = y["bc_kg_m3"] / ((1 + y["quadrature_error"]) * y["captured_fraction"])
    extra = bc * rho * number * _volume(median) * exp(4.5 * spread**2)
    area = pi * (n * m**2 * exp(2 * s**2) + number * median**2 * exp(2 * spread**2))
    coverage = rng.uniform(0.91, 0.97)

    def below(d, center, width, power):
        return 0.5 * erfc((power * width**2 - log(d / center)) / (sqrt(2) * width))

    def captured(upper):
        return sum(
            mass * (below(upper, d, w, 3) - below(25e-9, d, w, 3))
            for mass, d, w in [(primary, m, s), (extra, median, spread)]
        )

    upper = _increasing_root(
        lambda d: captured(d) - coverage * (primary + extra), 400e-9, 1e-3
    )
    return (
        (
            "A second untruncated lognormal mode with the same composition and "
            "known coarse_gsd was missed entirely by the original fit. Two sensors "
            "integrate both modes over all sizes, measuring total BC (total_bc_kg_m3 "
            "in kg/m³) and total external surface area (surface_m2_m3 in m²/m³). "
            "Infer the missing number median (coarse_m in m) and concentration "
            "(coarse_m3 in m⁻³). Design a continuous instrument retaining the "
            "25e-9 m lower bound. What upper diameter (upper_m in m) captures "
            "fraction coverage of combined full mass, and what fraction of all "
            "particles lie above it (number_overflow)? Check the original full BC "
            "mass using both the sectional corrections and an analytic moment."
        ),
        {
            "coarse_gsd": gsd,
            "total_bc_kg_m3": primary + extra,
            "surface_m2_m3": area,
            "coverage": coverage,
        },
        {
            "coarse_m": median,
            "coarse_m3": number,
            "upper_m": upper,
            "number_overflow": 1
            - (n * below(upper, m, s, 0) + number * below(upper, median, spread, 0))
            / (n + number),
        },
    )


def _oxidation(rng, x, y):
    air = x["pressure_Pa"] / (_R * x["temp_K"])
    background = x["background_mol_mol"][1] * air
    start = y["so2_mol_mol"] * air
    exchange = rng.uniform(0.00015, 0.00055)
    reaction = rng.uniform(0.0001, 0.00045)
    time = rng.uniform(950, 2300)
    factor = rng.uniform(1.5, 2.75)

    def gas(t, rate):
        decay = rate + reaction
        return start * exp(-decay * t) - background * rate * expm1(-decay * t) / decay

    rate = factor * exchange
    final = gas(time, rate)
    total = background + (start - background) * exp(-rate * time)
    reacted = reaction * (start - final + rate * time * background) / (rate + reaction)
    return (
        (
            "Age the post-pulse layer as a uniform fixed-volume box with continuous "
            "equal inflow of background air and outflow of mixed air. Exchange is "
            "first order. SO2 also undergoes first-order oxidation to nonvolatile "
            "sulfate, one mole per mole. NO2 stays inert. Initial and incoming "
            "sulfate are zero. Exchange removes sulfate at the same rate as gases. "
            "At age_s (s), no2_obs and so2_obs are gas concentrations in mol/m³. "
            "Infer constant exchange and oxidation rates (exchange_s, oxidation_s "
            "in s⁻¹). Repeat from the post-pulse state for the same time with only "
            "exchange multiplied by ventilation_factor. Report final SO2 (final_mol_m3 "
            "in mol/m³), retained sulfate and cumulative sulfate exported by outflow "
            "(retained_mol_m2, exported_mol_m2 in mol/m² of ground). Verify the "
            "total sulfur budget including gas inflow and outflow."
        ),
        {
            "age_s": time,
            "no2_obs": x["background_mol_mol"][0] * air
            + (x["tracer_mol_m3"] - x["background_mol_mol"][0] * air)
            * exp(-exchange * time),
            "so2_obs": gas(time, exchange),
            "ventilation_factor": factor,
        },
        {
            "exchange_s": exchange,
            "oxidation_s": reaction,
            "final_mol_m3": final,
            "retained_mol_m2": (total - final) * x["height_m"],
            "exported_mol_m2": (reacted - (total - final)) * x["height_m"],
        },
    )


def _recycle(rng, x, y):
    cores, counts = x["diameter_m"], x["number_m3"]
    first, second = x["doses_kg_m3"]

    def deposit(diam, dose):
        area = sum(n * d**2 for n, d in zip(counts, diam))
        return [cbrt(d**3 + 6 * dose * d**2 / (1250 * pi * area)) for d in diam]

    def inventory(diam):
        return [
            1250 * n * (_volume(d) - _volume(core))
            for d, core, n in zip(diam, cores, counts)
        ]

    coated = deposit(deposit(cores, first), second)
    # Put the calibration run across a change in the number of exposed cores.
    thin = (y["small_m"] - cores[0]) / 2
    thick = (coated[2] - cores[2]) / 2
    depth = thin + rng.uniform(0.08, 0.92) * (thick - thin)

    def strip(diam):
        return [max(core, d - 2 * depth) for d, core in zip(diam, cores)]

    retained = sum(inventory(strip(coated)))
    reverse = strip(deposit(deposit(cores, second), first))
    removed = first + second - sum(inventory(reverse))
    recovery = rng.uniform(0.35, 0.85)
    final = deposit(reverse, recovery * removed)
    return (
        (
            "A stripping stage after both doses erodes the same radial thickness "
            "of OC on every particle, stopping at bare BC. Total remaining OC is "
            "measured as remaining_kg_m3 (kg/m³). Infer the uncapped radial erosion "
            "(depth_m in m). Restart from bare cores, reverse dose order, apply the "
            "same erosion and redeposit fraction recovery of the stripped OC as a "
            "single pulse under the original surface rule, including bare cores. "
            "Return stripped OC before recycling (stripped_kg_m3 in kg/m³), final "
            "diameter of the initially smallest cohort (recycled_m in m), and "
            "fraction of final OC on the initially largest cohort (large_oc_share). "
            "Check the OC budget including unrecovered losses and identify exposed "
            "cores just before redeposition."
        ),
        {"remaining_kg_m3": retained, "recovery": recovery},
        {
            "depth_m": depth,
            "stripped_kg_m3": removed,
            "recycled_m": final[0],
            "large_oc_share": inventory(final)[2] / sum(inventory(final)),
        },
    )


_FOLLOWUPS = (
    _recoat,
    _separator,
    _scavenge,
    _remap,
    _chamber,
    _variable_activation,
    _evaporation,
    _coarse_tail,
    _oxidation,
    _recycle,
)


def extend(
    index: int, seed: int, inputs: dict, answers: dict
) -> tuple[str, dict, dict[str, float]]:
    """Generate extra observations and scalar predictions without altering the base case."""
    if not 0 <= index < len(_FOLLOWUPS):
        raise IndexError(index)
    rng = Random(f"particle-followup:{index}:{seed}")
    return _FOLLOWUPS[index](rng, inputs, answers)
