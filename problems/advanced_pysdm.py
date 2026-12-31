"""Follow-up experiments for the ten droplet and column problems."""

from math import exp, expm1, log, log1p, pi, sqrt
from random import Random
from statistics import NormalDist

from scipy.integrate import quad
from scipy.optimize import brentq

from problems.pysdm import _RD, _RV


def _activation(x, y, u):
    kelvin = 0.144 / (_RV * x["T_K"] * 1000)

    def cutoff(excess, coat=0.0, solubility=0.0):
        def residual(core):
            dry = (core**3 + coat**3) ** (1 / 3)
            kappa = (core**3 * y["kappa"] + coat**3 * solubility) / dry**3
            ratio = kelvin / dry

            def slope(g):
                water = g**3 - 1
                return 3 * kappa * g**4 - ratio * water * (water + kappa)

            g = brentq(slope, 1, 100)
            return ratio / g - log1p(kappa / (g**3 - 1)) - log1p(excess)

        return brentq(residual, 1e-9, 300e-9, xtol=1e-21)

    normal = NormalDist()
    levels = [0.0015, 0.0024, 0.0036, 0.005, 0.007]
    logs = [log(cutoff(s)) for s in levels]
    center, spread = log(u(35e-9, 46e-9)), u(0.48, 0.6)
    counts = [normal.cdf((center - d) / spread + u(-0.08, 0.08)) for d in logs]
    # Fit the noisy scan, never score against the latent population.
    scores = [normal.inv_cdf(p) for p in counts]
    mean = sum(logs) / len(logs)
    score = sum(scores) / len(scores)
    sigma = -sum((d - mean) ** 2 for d in logs) / sum(
        (d - mean) * z for d, z in zip(logs, scores)
    )
    mu = mean + sigma * score
    coat, hyg, target = u(8e-9, 13e-9), u(0.6, 0.8), u(0.0025, 0.0035)
    limit = cutoff(target, coat, hyg)
    z = (mu - log(limit)) / sigma
    return (
        (
            "A population of cores with this kappa has lognormal dry radii. At the "
            "same T_K a core activates when the imposed excess meets or exceeds its "
            "full equilibrium peak excess. At each scan_excess the corresponding "
            "active_fraction by number is noisy. Fit by equal-weight least squares "
            "in standard normal quantiles of those fractions. Report median_m (dry "
            "radius in m) and log_sd (standard deviation of natural log radius). "
            "Now add to every core the same dry volume as a sphere of radius coat_m "
            "(m), with coating hygroscopicity coat_kappa. Volumes add and dry-volume "
            "weighting sets the new kappa. Keep surface tension fixed. At test_excess "
            "report the smallest activating original core radius cutoff_m (m), the "
            "activated number fraction coated_active and the fraction core_volume "
            "of original dry core volume activated. Check the new peak and explain "
            "the ordering of the two fractions."
        ),
        {
            "scan_excess": levels,
            "active_fraction": counts,
            "coat_m": coat,
            "coat_kappa": hyg,
            "test_excess": target,
        },
        {
            "median_m": exp(mu),
            "log_sd": sigma,
            "cutoff_m": limit,
            "coated_active": normal.cdf(z),
            "core_volume": normal.cdf(z + 3 * sigma),
        },
    )


def _growth(x, y, u):
    start, gate = x["r0_m"], x["r1_m"]
    excess = x["excess"]
    rv_t = _RV * 283.15
    heat = 1000 * 2.48e6 / (0.025 * 283.15) * (2.48e6 / rv_t - 1)
    b = 4 / (3 * y["MAC"])
    uptake = u(0.28, 0.58)
    depletion = excess * uptake / (gate**3 - start**3)
    count = depletion * 1228 / (rv_t * 1000 * 4 * pi / 3)

    def elapsed(a, r, initial, coefficient):
        def inverse(radius):
            kn = 2.4e-5 / (radius * sqrt(2 * rv_t))
            d = 2.4e-5 * (1 + kn) / (1 + (b + 0.377) * kn + b * kn**2)
            humidity = initial - coefficient * (radius**3 - a**3)
            return radius * (heat + 1000 * rv_t / (1228 * d)) / humidity

        return quad(inverse, a, r)[0]

    clock = elapsed(start, gate, excess, depletion)
    retained = u(0.32, 0.76)
    left = excess * (1 - uptake)
    coefficient = depletion * retained
    limit = (gate**3 + left / coefficient) ** (1 / 3)
    delay = clock * u(1.5, 3)
    final = brentq(
        lambda r: elapsed(gate, r, left, coefficient) - delay,
        gate,
        limit - (limit - gate) * 1e-9,
        xtol=1e-20,
    )
    return (
        (
            "Repeat from r0_m and the same initial excess in a sealed isothermal "
            "fixed-volume chamber with identical drops and well-mixed ideal vapour. "
            "Keep the fitted MAC and growth law with instantaneous excess. Liquid "
            "volume displacement is negligible. The drops now reach r1_m after "
            "gate_s (s). Infer initial number density chamber_m3 (m⁻³). At this "
            "instant extract liquid drops intact, leaving number fraction retained "
            "and all gas. After a further delay_s (s), report survivor radius "
            "survivor_m (m) and residual_excess (RH minus one). Also predict "
            "asymptotic radius limit_m (m). Check the full water inventory including "
            "extracted drops and explain why the limit takes infinite time."
        ),
        {"gate_s": clock, "retained": retained, "delay_s": delay},
        {
            "chamber_m3": count,
            "survivor_m": final,
            "residual_excess": left - coefficient * (final**3 - gate**3),
            "limit_m": limit,
        },
    )


def _fallout(x, y, u):
    r, n = x["radii_m"], x["counts_m3"]
    mass = [v * d**3 for v, d in zip(n, r)]
    speed = [1.19e8 * r[0] ** 2, 8000 * r[1], 8000 * r[2], 201 * sqrt(r[3])]
    wind = y["updraft_m_s"]
    gradient, efficiency = u(0.24, 0.77), u(0.55, 0.9)

    def cleared(schedule):
        result = []
        for v in speed:
            displacement = peak = 0
            for seconds, updraft in schedule:
                displacement += (v - updraft) * seconds / x["depth_m"]
                peak = max(peak, displacement)
            q = min(1, peak)
            result.append(q * (1 - gradient * (1 - q)))
        return result

    def average(f, weights):
        return sum(a * b for a, b in zip(f, weights)) / sum(weights)

    time = x["time_s"]
    first = cleared([(time, wind)])
    pulse = u(3.0, 3.2)
    durations = [time, u(44, 48), u(86, 90)]
    last = cleared(list(zip(durations, [wind, pulse, -0.38])))
    return (
        (
            "Repeat with the same column totals but a common linear vertical profile. "
            "Relative to each class mean the concentration is 1 minus tilt at the "
            "bottom and 1 plus tilt at the top. A collector catches the same unknown "
            "fraction capture of all crossings. Under the inferred wind at time_s, "
            "caught_number and caught_mass are captured fractions of the initial "
            "totals. Infer tilt and capture. Reset that stratified column and impose "
            "three consecutive winds (positive upward) for stages_s (s) in order, "
            "first the inferred wind, then pulse_m_s (m/s), then −0.38 m/s. Motion "
            "continues above the top and the bottom absorbs. Report true cumulative "
            "fractions lost final_number and final_mass and the fraction late_mass "
            "of initial mass first lost in the third stage. Check the class budgets "
            "and quantify the error from counting only net final displacement."
        ),
        {
            "caught_number": efficiency * average(first, n),
            "caught_mass": efficiency * average(first, mass),
            "stages_s": durations,
            "pulse_m_s": pulse,
        },
        {
            "tilt": gradient,
            "capture": efficiency,
            "final_number": average(last, n),
            "final_mass": average(last, mass),
            "late_mass": average(last, mass) - average(first, mass),
        },
    )


def _collision(x, y, u):
    a, b = x["a_m"], x["b_m"]
    na, nb, events = x["na_m3"], x["nb_m3"], y["events_m3"]
    c = (a**3 + b**3) ** (1 / 3)
    split, removed, step = u(0.2, 0.75), u(0.28, 0.85), u(0.35, 0.7)
    radii = [a, b, c, c / 3 ** (1 / 3)]
    counts = [na - events, nb - events, events * (1 - split), 3 * split * events]

    def moment(order):
        return sum(n * r**order for n, r in zip(counts, radii))

    signal = moment(6) / (na * a**6 + nb * b**6)
    counts[2] *= 1 - removed
    speeds = [1.19e8 * a**2, *(8000 * r for r in radii[1:])]
    initial = counts.copy()
    total = 0.0
    for i in range(4):
        for j in range(i):
            kernel = (
                y["efficiency"]
                * pi
                * (radii[i] + radii[j]) ** 2
                * abs(speeds[i] - speeds[j])
            )
            pairs = step * initial[i] * initial[j] * kernel
            counts[i] -= pairs
            counts[j] -= pairs
            counts.append(pairs)
            radii.append((radii[i] ** 3 + radii[j] ** 3) ** (1 / 3))
            total += pairs
    return (
        (
            "Repeat the first step at the inferred efficiency. This time an unknown "
            "fraction breakup of its merger products immediately splits into three "
            "equal-volume spheres each. The measured sixth radius moment after breakup "
            "relative to its pre-collision value is radar_ratio. Infer breakup. Remove "
            "fraction skim of the intact merger products only. Advance for step_s (s) "
            "by one more Euler step between every unlike pair of remaining classes, "
            "same efficiency, no further breakup. Keep va for a_m and use 8000 r "
            "in m/s for all other input radii in m. Report new_events_m3 (second-step "
            "mergers per m³), new_reff_m (final effective radius in m) and final_radar "
            "(sixth moment relative to the original pre-collision value). Check second "
            "step number and volume closure accounting for the skim."
        ),
        {"radar_ratio": signal, "skim": removed, "step_s": step},
        {
            "breakup": split,
            "new_events_m3": total,
            "new_reff_m": moment(3) / moment(2),
            "final_radar": moment(6) / (na * a**6 + nb * b**6),
        },
    )


def _immersion(x, y, u):
    share = y["large_share"]
    active = u(0.32, 0.82)
    middle = u(247, 249)

    def survivors(t):
        warm = exp(8.934 - 0.517 * (x["warm_K"] - 273.15))
        sites = warm + active * (exp(8.934 - 0.517 * (t - 273.15)) - warm)
        return (1 - share) * exp(-sites * x["small_m2"]), share * exp(
            -sites * x["large_m2"]
        )

    a, b = survivors(middle)
    c, d = survivors(x["cold_K"])
    frozen = (a + b) ** 2 - (c + d) ** 2
    return (
        (
            "In a repeat, discard drops frozen by warm_K. Assume independent Poisson "
            "site counts in disjoint activation temperature intervals with means set "
            "by increments of cumulative density times immersed area. A treatment "
            "independently leaves each as-yet inactive site functional with probability "
            "potency. By mid_K (K), mid_loss of the warm survivors have frozen. Infer "
            "potency. Randomly merge all remaining liquid drops in independent pairs "
            "in a very large population, retaining all dust and site histories. A "
            "single active site freezes the whole pair. Report large_at_mid (large "
            "area number fraction just before pairing), pair_frozen (fraction of "
            "pairs freezing by cold_K) and large_given_ice (fraction of these frozen "
            "pairs containing at least one large-area parent). Check the prediction "
            "by resolving all three pair types."
        ),
        {"mid_K": middle, "mid_loss": 1 - (a + b) / (1 - x["warm_frozen"])},
        {
            "potency": active,
            "large_at_mid": b / (a + b),
            "pair_frozen": frozen / (a + b) ** 2,
            "large_given_ice": 1 - (a * a - c * c) / frozen,
        },
    )


def _homogeneous(x, y, u):
    def rate(d):
        return 10 ** (-900.7 + d * (8502 + d * (-26924 + 29180 * d)))

    first = rate(x["daw1"]) * x["first_s"]
    second = rate(x["daw2"]) * y["second_s"]
    small, large = [4 * pi / 3 * x[k] ** 3 for k in ("small_m", "large_m")]
    shape = u(0.7, 3.5)
    cells = int(u(3, 8))

    def liquid(volume, sections):
        k = shape * sections
        return exp(-first * volume - k * log1p(second * volume / k))

    a, b = liquid(small, cells), liquid(large, cells)
    w = x["large_share"]
    return (
        (
            "Repeat with unchanged stage one. Each parcel now spends a gamma-distributed "
            "time at daw2 with mean second_s and unknown dimensionless shape gamma_shape. "
            "Each parcel starts with identical counts. large_liquid is the ensemble "
            "mean fraction of original large drops still liquid at the end. Infer "
            "gamma_shape. Replace stage two by cells independent consecutive sections "
            "at daw2, each with the same shape and an equal share of the original mean "
            "duration. All drops in a parcel share its times but nucleate independently "
            "conditional on those times. Report ensemble frozen fractions by number "
            "segmented_number and mass segmented_mass and the probability both_frozen "
            "that a specified small and large drop in one parcel both freeze by the "
            "end. Compare this joint prediction to independent parcel histories and "
            "check the infinitely many sections limit."
        ),
        {"large_liquid": liquid(large, 1), "cells": cells},
        {
            "gamma_shape": shape,
            "segmented_number": 1 - (1 - w) * a - w * b,
            "segmented_mass": 1
            - ((1 - w) * a * small + w * b * large) / ((1 - w) * small + w * large),
            "both_frozen": 1 - a - b + liquid(small + large, cells),
        },
    )


def _optics(x, y, u):
    area, path = x["polluted_share"], y["path_kg_m2"]
    clean, dirty = x["clean_m3"], x["polluted_m3"]
    moved, offset = u(0.12, 0.33), u(0.008, 0.03)
    low, high = path * (1 - moved), path * (1 + moved * (1 - area) / area)

    def reflect(n, water):
        r = (3 * water / (4 * pi * 1000 * n * x["depth_m"])) ** (1 / 3)
        tau = 2 * pi * r**2 * n * x["depth_m"]
        return 0.15 * tau / (2 + 0.15 * tau)

    def views(f):
        a, b = clean + f * dirty * area / (1 - area), dirty * (1 - f)
        return a, b, reflect(a, low), reflect(b, high)

    def derivative(f):
        a, b, ra, rb = views(f)
        return ra * (1 - ra) / a - rb * (1 - rb) / b

    fractions = [u(0.08, 0.27), u(0.72, 0.92)]
    _, _, ra, rb = views(0)
    data = [offset + (1 - w) * ra + w * rb for w in fractions]
    best = brentq(derivative, 0, 0.99999)
    _, _, ra, rb = views(best)
    return (
        (
            "Starting from the retrieved common path, transfer an unknown fraction "
            "drain of clean-column water to polluted columns uniformly, conserving "
            "scene water and keeping numbers fixed. Two local footprints with polluted "
            "area fractions footprint_shares give corresponding readings albedos "
            "after transfer, both with the same unknown additive offset (reading minus "
            "true albedo). Infer drain and offset. Now redistribute droplet number "
            "from polluted to clean columns, conserving total number and holding "
            "the new local water paths fixed. Drops readjust to monodisperse sizes. "
            "Report the fraction relocate of polluted drops to shift for maximum "
            "true scene albedo and that maximum best_albedo. Use original scene areas "
            "throughout both transfers. Check conservation and justify global optimality."
        ),
        {"footprint_shares": fractions, "albedos": data},
        {
            "drain": moved,
            "offset": offset,
            "relocate": best,
            "best_albedo": (1 - area) * ra + area * rb,
        },
    )


def _rainout(x, y, u):
    split, end = y["after_warm"], x["remaining"]
    warm_return, cool_return = u(0.15, 0.5), u(0.18, 0.56)
    temp, retained = u(282, 291), u(0.52, 0.8)
    # Natural warm and cool endmembers can be nearly collinear with the vapour.
    tracer = u(0.025, 0.05)

    def isotope(initial, final, a, b, c, tag=0.0):
        def power(t):
            return expm1(a / t**2 + b / t + c)

        middle = (1 + initial) * split ** power(x["warm_K"])
        inventory = end * (1 + final)
        water = end + warm_return * (1 - split) + cool_return * (split - end)
        mixed = (
            inventory
            + warm_return * (1 + initial - split * middle)
            + cool_return * (split * middle - inventory + (split - end) * tag)
        ) / water
        residual = mixed * retained ** power(temp)
        return (
            mixed - 1,
            residual - 1,
            (mixed - retained * residual) / (1 - retained) - 1,
        )

    oxygen = isotope(x["d18O"], x["final_d18O"], 1137, -0.4156, -0.0020667)
    hydrogen = isotope(x["d2H"], y["final_d2H"], 24844, -76.248, 0.052612, tracer)
    return (
        (
            "Keep warm and cool rain pools separate. Label the entire cool pool by "
            "increasing its 2H delta by tag_delta through isotope exchange, leaving "
            "water mass and 18O unchanged. Return representative unknown "
            "fractions warm_return and cool_return of their respective masses to the "
            "final vapour by complete evaporation of the selected aliquots. Mixed "
            "vapour now measures mixed_d18O and mixed_d2H. Infer both return fractions "
            "without a total water measurement. A fresh Rayleigh stage at third_K (K) "
            "leaves fraction retained of the mixed vapour. Report pooled third-stage "
            "rain third_d18O and final residual vapour residual_d2H (dimensionless "
            "deltas). Check isotope closure including the tag and unreturned rain. Explain "
            "what would make the two-source inversion singular."
        ),
        {
            "tag_delta": tracer,
            "mixed_d18O": oxygen[0],
            "mixed_d2H": hydrogen[0],
            "third_K": temp,
            "retained": retained,
        },
        {
            "warm_return": warm_return,
            "cool_return": cool_return,
            "third_d18O": oxygen[2],
            "residual_d2H": hydrogen[1],
        },
    )


def _partition(x, y, u):
    depth, power = x["depth_m"], y["exponent"]
    low, slope = x["base_kg_m3"], x["top_kg_m3"] - x["base_kg_m3"]
    span = x["base_K"] - x["top_K"]
    edge, removal, warming = u(0.26, 0.5), u(0.25, 0.72), u(2, 5)

    def total_above(z):
        return depth * (1 - z) * (low + slope * (1 + z) / 2)

    def liquid_above(z, change):
        # Integrate in liquid-fraction base coordinates across the mixed layer.
        warm = (x["base_K"] + change - 270) / span
        width = 25 / span
        cold = warm + width

        def primitive(t):
            f = max(0, (cold - t) / width)
            return (
                depth
                * width
                * f ** (power + 1)
                * ((low + slope * cold) / (power + 1) - slope * width * f / (power + 2))
            )

        liquid = primitive(max(z, warm)) - primitive(1)
        if z < warm:
            liquid += total_above(z) - total_above(warm)
        return liquid

    lost = removal * total_above(edge)
    lost_liquid = removal * liquid_above(edge, 0)

    def ice_above(z):
        def ice(t):
            return total_above(t) - liquid_above(t, warming)

        return ice(z) - removal * ice(max(edge, z))

    ice = ice_above(0)
    median = brentq(lambda z: ice_above(z) - ice / 2, 0, 1)
    return (
        (
            "A single stripping event removes an unknown uniform fraction stripped "
            "of each phase everywhere above an unknown height edge_m (m above base) "
            "inside the mixed layer. Lower levels are unaffected. The measured "
            "remaining phase paths are left_liquid and left_ice (kg/m²). Infer "
            "edge_m and stripped. Next raise every temperature by warming_K (K) "
            "and repartition the remaining local condensate by the fitted law with "
            "no mass transport. Report warmed_liquid (kg/m²) and ice_median_m (m "
            "above base dividing the new ice path equally). Check total closure "
            "and explain why the phase losses identify the stripping height."
        ),
        {
            "left_liquid": y["liquid_kg_m2"] - lost_liquid,
            "left_ice": y["ice_kg_m2"] - (lost - lost_liquid),
            "warming_K": warming,
        },
        {
            "edge_m": edge * depth,
            "stripped": removal,
            "warmed_liquid": total_above(0) - lost - ice,
            "ice_median_m": depth * median,
        },
    )


def _ascent(x, y, u):
    fraction, entrain = u(0.32, 0.5), u(0.15, 0.4)
    warming, humidity = u(2, 4), u(0.22, 0.35)
    later = u(0.68, 0.88)
    k = _RD / 1005
    epsilon = _RD / _RV

    def saturation(t):
        return 611.2 * exp(17.67 * (t - 273.15) / (t - 29.65))

    def crossing(level):
        t0 = x["T_K"]
        end = t0 * (y["pressure_Pa"] / x["p_Pa"]) ** k
        t = t0 + level * (end - t0)
        p = x["p_Pa"] * (t / t0) ** (1 / k)
        original = x["RH"] * saturation(t0) / x["p_Pa"]
        incoming = humidity * saturation(t + warming) / p
        mixing = (1 - entrain) * epsilon * original / (
            1 - original
        ) + entrain * epsilon * incoming / (1 - incoming)
        share = mixing / (epsilon + mixing)
        mixed = t + entrain * warming
        gas = _RD / (1 - share + epsilon * share)
        final = brentq(
            lambda temp: p * share * (temp / mixed) ** (1 / k) - saturation(temp),
            mixed - 45,
            mixed,
        )
        z = level * y["height_m"] + (mixed - final) * gas / (9.80665 * k)
        return z, p * (final / mixed) ** (1 / k)

    initial, pressure = crossing(fraction)
    shifted, new_pressure = crossing(later)
    return (
        (
            "Repeat the ascent with instantaneous isobaric entrainment at fraction "
            "mix_level of the original saturation height. Environmental air is "
            "warmer by excess_K (K) than the ascending air there and has RH env_RH. "
            "Mix temperature and vapour/dry-air mass ratio by dry-air mass, with "
            "no condensation during mixing. Resume the same ascent law from the "
            "mixed state with its new invariants. First saturation now occurs at "
            "cloud_Pa (Pa). Infer entrained (environmental fraction of mixed dry-air "
            "mass) and cloud_m (new saturation height in m above origin). In a "
            "separate run delay the single pulse to fraction later_level of the "
            "original saturation height, keeping entrained, excess_K and env_RH "
            "unchanged. Report delayed_m and delayed_Pa (saturation height in m "
            "above origin and pressure in Pa). Check vapour inventory through "
            "mixing and verify both segments remain unsaturated before cloud base."
        ),
        {
            "mix_level": fraction,
            "excess_K": warming,
            "env_RH": humidity,
            "cloud_Pa": pressure,
            "later_level": later,
        },
        {
            "entrained": entrain,
            "cloud_m": initial,
            "delayed_m": shifted,
            "delayed_Pa": new_pressure,
        },
    )


_EXPERIMENTS = (
    _activation,
    _growth,
    _fallout,
    _collision,
    _immersion,
    _homogeneous,
    _optics,
    _rainout,
    _partition,
    _ascent,
)


def extend(
    index: int, seed: int, inputs: dict, answers: dict
) -> tuple[str, dict, dict]:
    """Generate only the new question, nested input fields and flat answer additions."""
    if not 0 <= index < len(_EXPERIMENTS):
        raise IndexError(index)
    uniform = Random(f"droplet:{index}:{seed}").uniform
    return _EXPERIMENTS[index](inputs, answers, uniform)
