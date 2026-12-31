"""Seeded particle-resolved diagnostics with independent, stdlib-only references."""

from math import erf, exp, log, log1p, pi, sqrt
from random import Random

TITLES = [
    "Reconstruct a hydrated particle",
    "Track soot through a collision sequence",
    "Resolve mixing across chemical groups",
    "Measure redistribution by size-bin averaging",
    "Separate curvature from water uptake",
    "Invert a cloud activation threshold",
    "Unmix two overlapping number modes",
    "Audit a sectional mass estimate",
    "Diagnose plume entrainment with a tracer",
    "Partition two condensable pulses",
]

KERNELS = [
    ["AeroParticle.species_mass", "AeroParticle.solute_kappa", "AeroParticle.density"],
    ["AeroParticle.coagulate", "AeroParticle.diameter", "AeroParticle.species_mass"],
    ["AeroState.mixing_state"],
    ["AeroState.bin_average_comp", "AeroState.masses", "AeroState.mixing_state"],
    ["AeroParticle.diameter", "AeroParticle.species_mass"],
    ["AeroParticle.crit_rel_humid", "AeroParticle.crit_diameter"],
    ["AeroMode.num_dist", "BinGrid.widths"],
    ["AeroBinned.add_aero_dist", "AeroBinned.vol_conc", "BinGrid.widths"],
    ["GasState.molar_conc_to_ppb", "GasState.add_scaled", "EnvState.ppb_to_conc"],
    ["AeroParticle.set_vols", "AeroParticle.diameter", "AeroParticle.species_mass"],
]

# BC, organic matter, sulfate surrogate and liquid water, in that order.
_NAMES = ("BC", "OC", "SO4", "H2O")
_RHO = (1800, 1250, 1770, 1000)
_MW = (0.012, 0.150, 0.132, 0.018)
_KAPPA = (0, 0.10, 0.61, 0)
# PartMC model constants (https://github.com/compdyn/partmc/blob/master/src/constants.F90).
_R = 8.314472
_NA = 6.02214179e23
_MATERIALS = (
    "Assume compact spheres and additive volumes. Diameters are in m, masses "
    "in kg and fractions dimensionless. For BC, OC, SO4 (sulfate surrogate) "
    "and H2O respectively, use densities 1800, 1250, 1770, 1000 kg/m³, "
    "molar masses 0.012, 0.150, 0.132, 0.018 kg/mol and κ values 0, 0.10, "
    "0.61, 0. "
)
_KOHLER = (
    "Use full κ-Köhler equilibrium with dry-volume-weighted κ, surface tension "
    "0.073 N/m, R = 8.314472 J/(mol K), temperature in K and pressure 100000 Pa. "
    "The salt volume fraction is the dry SO4 volume fraction. "
)
_MIXING = (
    "Use equal number weights and natural-log Shannon entropies of dry mass "
    "fractions. Dα is exp(mass-weighted mean particle entropy), Dγ is exp(bulk "
    "entropy), and χ = (Dα−1)/(Dγ−1). "
)
_GRID = (
    "Number concentrations are in m⁻³. Modes are lognormal in diameter with "
    "number median diameters in m and geometric standard deviations gsd. "
    "Halve the diameter bounds to form a radius grid with equal bin widths "
    "in ln radius. Integrate "
    "midpoint densities per unit ln radius with their log widths, without "
    "renormalizing. "
)


def _volume(d_m):
    return pi / 6 * d_m**3


def _entropy(row):
    return -sum(x / sum(row) * log(x / sum(row)) for x in row if x)


def _diversity(rows):
    bulk = [sum(col) for col in zip(*rows)]
    alpha = exp(sum(sum(row) * _entropy(row) for row in rows) / sum(bulk))
    gamma = exp(_entropy(bulk))
    return alpha, gamma, (alpha - 1) / (gamma - 1)


def _increasing_root(function, lo, hi):
    for _ in range(70):
        mid = (lo + hi) / 2
        if function(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _reconstruct(rng):
    dry = rng.uniform(80e-9, 180e-9)
    wet = dry * rng.uniform(1.15, 1.6)
    bc = rng.uniform(0.1, 0.3)
    salt = rng.uniform(0.2, 0.6)
    fractions = [bc, 1 - bc - salt, salt]
    specific = [x / rho for x, rho in zip(fractions, _RHO)]
    mass = _volume(dry) / sum(specific)
    water = (_volume(wet) - _volume(dry)) * _RHO[3]
    return (
        (
            "Given dry mass, dry and hydrated diameters and dry BC mass fraction, "
            "infer the dry SO4 mass fraction (salt_fraction), water mass (water_kg), "
            "dry volume-weighted kappa (kappa) and wet bulk density in kg/m³ "
            "(density_kg_m3). "
            "Quantify the dry volume error if OC and SO4 had equal mass shares of "
            "the non-BC material."
        ),
        {"dry_m": dry, "wet_m": wet, "dry_kg": mass, "bc_fraction": bc},
        {
            "salt_fraction": salt,
            "water_kg": water,
            "kappa": sum(v * k for v, k in zip(specific, _KAPPA)) / sum(specific),
            "density_kg_m3": (water + mass) / _volume(wet),
        },
    )


def _collisions(rng):
    cut = 129e-9
    diam = [
        rng.uniform(lo, lo + 12e-9)
        for lo in (58e-9, 81e-9, 99e-9, 89e-9, 63e-9, 145e-9)
    ]
    bc = [rng.uniform(0.05, 0.85) for _ in diam]
    v = list(map(_volume, diam))
    products = [sum(v[:3]), sum(v[3:5]), v[5]]
    soot = [x * y for x, y in zip(v, bc)]
    return (
        (
            "Six equally represented dry particles have given BC volume fractions "
            "and OC remainders. With zero-based indices, merge 0 with 1, then that "
            "product with 2. Separately merge 3 with 4 and leave 5 intact. Assume "
            "perfect coalescence. Report the triple product's diameter (triple_m), "
            "the fraction of initial total surface area lost (area_loss), and the "
            "fraction of all BC mass now in products including survivors strictly "
            "above cut_m (large_bc_share). Check BC conservation in kg and explain "
            "why surface area behaves differently."
        ),
        {"diameter_m": diam, "bc_volume_fraction": bc, "cut_m": cut},
        {
            "triple_m": (sum(x**3 for x in diam[:3])) ** (1 / 3),
            "area_loss": 1
            - sum(x ** (2 / 3) for x in products) / sum(x ** (2 / 3) for x in v),
            "large_bc_share": sum(
                m
                for m, w in zip([sum(soot[:3]), sum(soot[3:5]), soot[5]], products)
                if w > _volume(cut)
            )
            / sum(soot),
        },
    )


def _mixing(rng):
    rows = [[rng.uniform(1e-19, 1e-18) for _ in _NAMES] for _ in range(5)]
    for j, row in enumerate(rows):
        row[j % 3] *= 9
        row[3] *= 6
    dry = [r[:3] for r in rows]
    alpha, gamma, chi = _diversity(dry)
    grouped = _diversity([[b, o + s] for b, o, s in dry])[2]
    return (
        _MIXING + "Rows contain individual BC, OC, SO4, H2O masses in kg. "
        "Exclude water. Return alpha, gamma, chi for the "
        "three dry species, then grouped_chi with OC and SO4 treated as one "
        "component. Quantify the change and explain what the grouping hides.",
        {"masses_kg": rows},
        {"alpha": alpha, "gamma": gamma, "chi": chi, "grouped_chi": grouped},
    )


def _averaging(rng):
    diam = [
        rng.uniform(i, i + 9e-9) for i in (54e-9, 75e-9, 88e-9, 110e-9, 142e-9, 180e-9)
    ]
    bc = [rng.uniform(i, i + 0.08) for i in (0.8, 0.25, 0.42, 0.08, 0.63, 0.15)]
    volumes = list(map(_volume, diam))
    before = [v * x for v, x in zip(volumes, bc)]
    after = []
    for i in (0, 3):
        vs = volumes[i : i + 3]
        pooled = sum(before[i : i + 3]) / sum(vs)
        after.extend(v * pooled for v in vs)
    rows = [[b * _RHO[0], (v - b) * _RHO[1]] for b, v in zip(after, volumes)]
    return (
        _MIXING + "Dry BC/OC particles have the stated BC volume fractions. "
        "Average composition separately within diameter bins [50e-9, 100e-9) "
        "and [100e-9, 200e-9) m, pooling species volumes and preserving each "
        "particle's volume. Return the smallest particle's final BC mass (small_bc_kg), "
        "the total BC mass moved (moved_kg, half the sum of absolute changes), "
        "and final chi. Quantify how using the arithmetic mean of volume "
        "fractions instead would bias BC mass in the first bin.",
        {"diameter_m": diam, "bc_volume_fraction": bc},
        {
            "small_bc_kg": rows[0][0],
            "moved_kg": 0.5 * _RHO[0] * sum(abs(x - y) for x, y in zip(before, after)),
            "chi": _diversity(rows)[2],
        },
    )


def _uptake(rng):
    dry = rng.uniform(32e-9, 85e-9)
    frac = rng.uniform(0.28, 0.72)
    temp = rng.uniform(278, 303)
    low, high = rng.uniform(0.55, 0.72), rng.uniform(0.88, 0.96)
    k = frac * _KAPPA[2] + (1 - frac) * _KAPPA[1]
    a = 4 * 0.073 * 0.018 / (1000 * _R * temp * dry)

    def uptake(rh):
        # Solve for liquid volume per unit dry volume on the stable branch.
        return _increasing_root(
            lambda x: x / (x + k) * exp(a / (1 + x) ** (1 / 3)) - rh,
            0,
            k * rh / (1 - rh),
        )

    x, y = uptake(low), uptake(high)
    return (
        _KOHLER + "A dry OC/SO4 particle equilibrates at two prescribed RH "
        "fractions in an infinite reservoir. Use the stable equilibrium branch. "
        "Return high-RH wet diameter (wet_m), additional water mass between "
        "low and high RH (gain_kg), and the ratio of high-RH water mass to "
        "that predicted without curvature (kelvin_ratio). Interpret the "
        "fractional bias of the flat-interface approximation relative to "
        "full equilibrium.",
        {
            "dry_m": dry,
            "salt_volume_fraction": frac,
            "temp_K": temp,
            "rh_low": low,
            "rh_high": high,
        },
        {
            "wet_m": dry * (1 + y) ** (1 / 3),
            "gain_kg": (y - x) * _volume(dry) * 1000,
            "kelvin_ratio": y * (1 - high) / (k * high),
        },
    )


def _activation(rng):
    temp = rng.uniform(276, 299)
    frac = rng.uniform(0.2, 0.75)
    supersat = rng.uniform(0.0014, 0.0055)
    median = rng.uniform(70e-9, 110e-9)
    gsd = rng.uniform(1.45, 1.85)
    k = frac * _KAPPA[2] + (1 - frac) * _KAPPA[1]

    # At the maximum of S, eliminate wet diameter in favour of dry/wet volume.
    def kelvin_term(z):
        return 3 * k * z / ((1 - z) * (1 - (1 - k) * z))

    z = _increasing_root(
        lambda q: kelvin_term(q) + log1p(-q) - log1p(-(1 - k) * q) - log1p(supersat),
        0,
        0.9,
    )
    wet = 4 * 0.073 * 0.018 / (1000 * _R * temp * kelvin_term(z))
    dry = wet * z ** (1 / 3)
    return (
        _KOHLER + "All OC/SO4 particles have the same dry volume composition. "
        "Find the dry diameter whose exact critical saturation equals the "
        "imposed saturation ratio S = 1 + supersaturation. "
        "Return this threshold (threshold_m), corresponding critical wet "
        "diameter (critical_m) and activated number fraction (active_fraction) "
        "for an untruncated lognormal dry number distribution with the given "
        "median and geometric standard deviation. Ignore kinetics and vapor "
        "depletion. Check the critical saturation on both sides of the threshold.",
        {
            "salt_volume_fraction": frac,
            "temp_K": temp,
            "supersaturation": supersat,
            "median_m": median,
            "gsd": gsd,
        },
        {
            "threshold_m": dry,
            "critical_m": wet,
            "active_fraction": 0.5
            * (1 - erf(log(dry / median) / (sqrt(2) * log(gsd)))),
        },
    )


def _log_bins(median, gsd, lo, hi, n):
    width = log(hi / lo) / n
    for i in range(n):
        d = lo * exp((i + 0.5) * width)
        z = log(d / median) / log(gsd)
        yield d, width * exp(-0.5 * z * z) / (sqrt(2 * pi) * log(gsd))


def _unmix(rng):
    medians = [rng.uniform(50e-9, 72e-9), rng.uniform(115e-9, 175e-9)]
    gsds = [rng.uniform(1.5, 1.9), rng.uniform(1.4, 1.7)]
    numbers = [rng.uniform(3e8, 3e9) for _ in medians]
    measured = [0.0, 0.0]
    for median, gsd, number in zip(medians, gsds, numbers):
        for i, (_, weight) in enumerate(_log_bins(median, gsd, 25e-9, 400e-9, 8)):
            measured[i // 4] += number * weight
    return (
        _GRID + "Two pure OC modes have unknown number concentrations. An instrument "
        "reports summed midpoint concentrations for the first and last four bins of "
        "an eight-bin grid from 25e-9 to 400e-9 m, respectively. Infer both "
        "untruncated mode concentrations (first_m3, second_m3 in input order) "
        "and predict their combined midpoint concentration (window_m3) on a "
        "separate four-bin grid from 70e-9 to 140e-9 m. Quantify how much of the lower "
        "instrument channel comes from the second mode.",
        {"medians_m": medians, "gsd": gsds, "channels_m3": measured},
        {
            "first_m3": numbers[0],
            "second_m3": numbers[1],
            "window_m3": sum(
                n * w
                for m, s, n in zip(medians, gsds, numbers)
                for _, w in _log_bins(m, s, 70e-9, 140e-9, 4)
            ),
        },
    )


def _sectional(rng):
    median = rng.uniform(120e-9, 180e-9)
    gsd = rng.uniform(1.65, 1.95)
    number = rng.uniform(1e9, 3e9)
    bc = rng.uniform(0.08, 0.35)
    rho = 1 / (bc / _RHO[0] + (1 - bc) / _RHO[1])
    mass = (
        number
        * rho
        * sum(_volume(d) * w for d, w in _log_bins(median, gsd, 25e-9, 400e-9, 5))
    )
    full = number * rho * _volume(median) * exp(4.5 * log(gsd) ** 2)

    def cumulative(d):
        return 0.5 * (
            1 + erf((log(d / median) - 3 * log(gsd) ** 2) / (sqrt(2) * log(gsd)))
        )

    captured = cumulative(400e-9) - cumulative(25e-9)
    return (
        _GRID + "Represent one internally mixed BC/OC mode with constant BC "
        "mass fraction on five bins from 25e-9 to 400e-9 m. Return sectional "
        "BC mass concentration in kg/m³ (bc_kg_m3), the fraction of exact "
        "continuous total mass within the bounds (captured_fraction), and the signed relative "
        "error of sectional total mass against the exact in-range mass "
        "(quadrature_error, estimate/reference − 1). Quantify the separate "
        "contribution of the omitted tails to the full mass discrepancy.",
        {"median_m": median, "gsd": gsd, "number_m3": number, "bc_mass_fraction": bc},
        {
            "bc_kg_m3": mass * bc,
            "captured_fraction": captured,
            "quadrature_error": mass / (full * captured) - 1,
        },
    )


def _plume(rng):
    temp, pressure = rng.uniform(275, 305), rng.uniform(79000, 102000)
    source = [rng.uniform(25e-9, 50e-9), rng.uniform(8e-9, 18e-9)]
    background = [rng.uniform(1e-9, 5e-9), rng.uniform(0.3e-9, 1.5e-9)]
    f = rng.uniform(0.18, 0.76)
    emission = rng.uniform(0.4e-8, 1.8e-7)
    air = pressure / (_R * temp)
    height = rng.uniform(250, 1200)
    tracer = (f * source[0] + (1 - f) * background[0]) * air
    so2 = (f * source[1] + (1 - f) * background[1]) * air + emission
    return (
        (
            "Mix two ideal gas parcels at identical temperature (K) and pressure (Pa). "
            "Each input pair gives [NO2, SO2] mole fractions in mol/mol. "
            "Treat NO2 as inert and use its observed concentration in "
            "mol/m³ to infer the source air mole fraction (source_fraction). A "
            "trace pulse then adds SO2 in mol/m³ of mixture at fixed air density. "
            "Assume no chemical losses. Return final SO2 mole fraction in mol/mol "
            "(so2_mol_mol) and column abundance in molecules/m² "
            "(column_molecules_m2) through the uniform layer (height_m in m). "
            "Use R=8.314472 J/(mol K) and NA=6.02214179e23 mol⁻¹. "
            "Quantify what fraction of final "
            "SO2 came from the pulse."
        ),
        {
            "temp_K": temp,
            "pressure_Pa": pressure,
            "source_mol_mol": source,
            "background_mol_mol": background,
            "tracer_mol_m3": tracer,
            "pulse_mol_m3": emission,
            "height_m": height,
        },
        {
            "source_fraction": f,
            "so2_mol_mol": so2 / air,
            "column_molecules_m2": so2 * _NA * height,
        },
    )


def _pulses(rng):
    diam = [
        rng.uniform(40e-9, 55e-9),
        rng.uniform(82e-9, 110e-9),
        rng.uniform(155e-9, 195e-9),
    ]
    counts = [rng.uniform(2e8, 9e8) for _ in diam]
    doses = [rng.uniform(1e-9, 5e-9) for _ in range(2)]
    # Evolve cohort inventories, allocating a pulse by initial cohort surface.
    core = [n * _volume(d) for n, d in zip(counts, diam)]
    inventory = core.copy()
    for dose in doses:
        areas = [n ** (1 / 3) * v ** (2 / 3) for n, v in zip(counts, inventory)]
        for i, area in enumerate(areas):
            inventory[i] += dose / _RHO[1] * area / sum(areas)
    small = (inventory[0] - core[0]) * _RHO[1]
    initial_share = (
        counts[0] * diam[0] ** 2 / sum(n * d * d for n, d in zip(counts, diam))
    )
    return (
        (
            "Three monodisperse populations of pure BC receive two nonvolatile "
            "OC doses in sequence. Each dose (kg/m³ of air) deposits completely "
            "in proportion to the total surface of each cohort just before that "
            "dose. Recompute areas between doses only. Number concentrations "
            "(m⁻³) remain fixed. Return final diameter of the initially smallest "
            "cohort (small_m), its OC mass concentration in kg/m³ (small_oc_kg_m3) and "
            "the ratio of that mass to the value for a single combined pulse "
            "(split_ratio). Verify OC conservation and quantify the direction of "
            "the bias from fixed initial areas."
        ),
        {"diameter_m": diam, "number_m3": counts, "doses_kg_m3": doses},
        {
            "small_m": diam[0] * (inventory[0] / core[0]) ** (1 / 3),
            "small_oc_kg_m3": small,
            "split_ratio": small / (initial_share * sum(doses)),
        },
    )


_BUILDERS = [
    _reconstruct,
    _collisions,
    _mixing,
    _averaging,
    _uptake,
    _activation,
    _unmix,
    _sectional,
    _plume,
    _pulses,
]


def build(index: int, seed: int) -> tuple[str, dict, dict[str, float]]:
    """Build the prompt and public numerical case without importing PyPartMC."""
    if not 0 <= index < len(_BUILDERS):
        raise IndexError(index)
    prompt, inputs, expected = _BUILDERS[index](Random(seed))
    if index != 8:
        prompt = _MATERIALS + prompt
    return prompt, inputs, expected


def _environment(p, x, rh):
    env = p.EnvState(
        {
            "rel_humidity": rh,
            "latitude": 0.0,
            "longitude": 0.0,
            "altitude": 0.0,
            "start_time": 0.0,
            "start_day": 1,
        }
    )
    env.set_temperature(x["temp_K"])
    env.pressure = x.get("pressure_Pa", 100000.0)
    return env


def _native_plume(p, x):
    env = _environment(p, x, 0.0)
    data = p.GasData(("NO2", "SO2"))

    def gas(pair):
        state = p.GasState(data)
        state[0], state[1] = pair
        return state

    added = gas([x["tracer_mol_m3"], x["pulse_mol_m3"]])
    added.molar_conc_to_ppb(env)
    source = gas([v * 1e9 for v in x["source_mol_mol"]])
    mix = gas([v * 1e9 for v in x["background_mol_mol"]])
    f = (added.mix_rat("NO2") - mix.mix_rat("NO2")) / (
        source.mix_rat("NO2") - mix.mix_rat("NO2")
    )
    mix.scale(1 - f)
    mix.add_scaled(source, f)
    added[0] = 0.0
    mix.add(added)
    so2 = mix.mix_rat("SO2")
    return {
        "source_fraction": f,
        "so2_mol_mol": so2 * 1e-9,
        "column_molecules_m2": env.ppb_to_conc(so2) * x["height_m"],
    }


def _native_reconstruct(p, data, x):
    mass = x["dry_kg"]
    bc = mass * x["bc_fraction"]
    other = mass - bc
    volume = data.diam2vol(x["dry_m"])
    water = data.diam2vol(x["wet_m"]) - volume
    # Fit the unknown split to the dry diameter using native particle geometry.
    lo, hi = 0.0, other
    for _ in range(55):
        salt = (lo + hi) / 2
        particle = p.AeroParticle(
            data,
            [
                bc / data.density("BC"),
                (other - salt) / data.density("OC"),
                salt / data.density("SO4"),
                water,
            ],
        )
        if particle.dry_diameter > x["dry_m"]:
            lo = salt
        else:
            hi = salt
    return {
        "salt_fraction": particle.species_mass("SO4") / mass,
        "water_kg": particle.species_mass("H2O"),
        "kappa": particle.solute_kappa,
        "density_kg_m3": particle.density,
    }


def _carbon_particles(p, data, x):
    for d, f in zip(x["diameter_m"], x["bc_volume_fraction"]):
        v = data.diam2vol(d)
        yield p.AeroParticle(data, [f * v, (1 - f) * v, 0.0, 0.0])


def _native_collisions(p, data, x):
    particles = list(_carbon_particles(p, data, x))
    area = sum(q.diameter**2 for q in particles)
    total = sum(q.species_mass("BC") for q in particles)
    a, b, c, d, e, f = particles
    final = [a.coagulate(b).coagulate(c), d.coagulate(e), f]
    large = sum(q.species_mass("BC") for q in final if q.diameter > x["cut_m"])
    return {
        "triple_m": final[0].diameter,
        "area_loss": 1 - sum(q.diameter**2 for q in final) / area,
        "large_bc_share": large / total,
    }


def _population(p, data, particles):
    pop = p.AeroState(data, len(particles), "flat")
    for particle in particles:
        # Hand-built particles default to unassigned weight indices.
        particle.weight_group = particle.weight_class = 1
        pop.add_particle(particle)
    return pop


def _native_mixing(p, data, x):
    pop = _population(
        p,
        data,
        [
            p.AeroParticle(data, [m / r for m, r in zip(row, data.densities)])
            for row in x["masses_kg"]
        ],
    )
    alpha, gamma, chi = pop.mixing_state(exclude=["H2O"])
    grouped = pop.mixing_state(exclude=["H2O"], group=["OC", "SO4"])[2]
    return {"alpha": alpha, "gamma": gamma, "chi": chi, "grouped_chi": grouped}


def _native_averaging(p, data, x):
    pop = _population(p, data, list(_carbon_particles(p, data, x)))
    before = pop.masses(include=["BC"])
    pop.bin_average_comp(p.BinGrid(2, "log", 25e-9, 100e-9))
    after = pop.masses(include=["BC"])
    moved = sum(max(0.0, b - a) for a, b in zip(before, after))
    return {"small_bc_kg": after[0], "moved_kg": moved, "chi": pop.mixing_state()[2]}


def _seed_particle(p, data, x, diameter):
    volume = data.diam2vol(diameter)
    salt = x["salt_volume_fraction"] * volume
    return p.AeroParticle(data, [0.0, volume - salt, salt, 0.0])


def _native_uptake(p, data, x):
    q = _seed_particle(p, data, x, x["dry_m"])
    rh = x["rh_high"]
    p.condense_equilib_particle(_environment(p, x, x["rh_low"]), data, q)
    low = q.species_mass("H2O")
    p.condense_equilib_particle(_environment(p, x, rh), data, q)
    water = q.species_mass("H2O")
    flat = q.dry_volume * q.solute_kappa * data.density("H2O") * rh / (1 - rh)
    return {
        "wet_m": q.diameter,
        "gain_kg": water - low,
        "kelvin_ratio": water / flat,
    }


def _native_activation(p, data, x):
    from statistics import NormalDist

    env = _environment(p, x, 0.9)
    lo, hi = 10e-9, 500e-9
    for _ in range(50):
        q = _seed_particle(p, data, x, (lo + hi) / 2)
        if q.crit_rel_humid(env) > 1 + x["supersaturation"]:
            lo = q.dry_diameter
        else:
            hi = q.dry_diameter
    dry = q.dry_diameter
    dist = NormalDist(log(x["median_m"]), log(x["gsd"]))
    return {
        "threshold_m": dry,
        "critical_m": q.crit_diameter(env),
        "active_fraction": 1 - dist.cdf(log(dry)),
    }


def _distribution(p, data, median, gsd, number=1.0, bc=0.0):
    from math import log10

    mode = {
        "mass_frac": [{"BC": [bc]}, {"OC": [1 - bc]}],
        "diam_type": "geometric",
        "mode_type": "log_normal",
        "num_conc": number,
        "geom_mean_diam": median,
        "log10_geom_std_dev": log10(gsd),
    }
    return p.AeroDist(data, [{"carbon": mode}])


def _native_unmix(p, data, x):
    grid = p.BinGrid(8, "log", 12.5e-9, 200e-9)
    window = p.BinGrid(4, "log", 35e-9, 70e-9)
    responses = []
    for m, s in zip(x["medians_m"], x["gsd"]):
        dist = _distribution(p, data, m, s)
        mode = dist.mode(0)
        bins = [n * w for n, w in zip(mode.num_dist(grid, data), grid.widths)]
        test = sum(n * w for n, w in zip(mode.num_dist(window, data), window.widths))
        responses.append((sum(bins[:4]), sum(bins[4:]), test))
    (a, b, u), (c, d, v) = responses
    low, high = x["channels_m3"]
    first = (d * low - c * high) / (a * d - b * c)
    second = (high - b * first) / d
    return {"first_m3": first, "second_m3": second, "window_m3": u * first + v * second}


def _native_sectional(p, data, x):
    from statistics import NormalDist

    dist = _distribution(
        p, data, x["median_m"], x["gsd"], x["number_m3"], x["bc_mass_fraction"]
    )
    grid = p.BinGrid(5, "log", 12.5e-9, 200e-9)
    binned = p.AeroBinned(data, grid)
    binned.add_aero_dist(grid, dist)
    masses = [
        rho * sum(v * w for v, w in zip(row, grid.widths))
        for rho, row in zip(data.densities, binned.vol_conc)
    ]
    mode = dist.mode(0)
    sigma = log(mode.gsd)
    log_radius = NormalDist(log(mode.char_radius) + 3 * sigma**2, sigma)
    captured = log_radius.cdf(log(grid.edges[-1])) - log_radius.cdf(log(grid.edges[0]))
    density = sum(r * f for r, f in zip(data.densities, mode.vol_frac))
    full = (
        density * dist.num_conc * data.rad2vol(mode.char_radius) * exp(4.5 * sigma**2)
    )
    return {
        "bc_kg_m3": masses[0],
        "captured_fraction": captured,
        "quadrature_error": sum(masses) / (full * captured) - 1,
    }


def _native_pulses(p, data, x):
    counts = x["number_m3"]

    def run(doses):
        pop = [
            p.AeroParticle(data, [data.diam2vol(d), 0.0, 0.0, 0.0])
            for d in x["diameter_m"]
        ]
        for dose in doses:
            area = sum(n * pi * q.diameter**2 for n, q in zip(counts, pop))
            for q in pop:
                volumes = q.volumes
                volumes[1] += dose * pi * q.diameter**2 / area / data.density("OC")
                q.set_vols(volumes)
        return pop[0]

    small = run(x["doses_kg_m3"])
    combined = run([sum(x["doses_kg_m3"])])
    oc = small.species_mass("OC")
    return {
        "small_m": small.diameter,
        "small_oc_kg_m3": counts[0] * oc,
        "split_ratio": oc / combined.species_mass("OC"),
    }


def native(index: int, inputs: dict) -> dict[str, float]:
    """Exercise the installed process APIs for a public case."""
    if not 0 <= index < len(_BUILDERS):
        raise IndexError(index)
    import PyPartMC as p

    if index == 8:
        return _native_plume(p, inputs)
    data = p.AeroData(
        [
            {name: [rho, 0, mw, k, 0, 0]}
            for name, rho, mw, k in zip(_NAMES, _RHO, _MW, _KAPPA)
        ]
    )
    routes = [
        _native_reconstruct,
        _native_collisions,
        _native_mixing,
        _native_averaging,
        _native_uptake,
        _native_activation,
        _native_unmix,
        _native_sectional,
        None,
        _native_pulses,
    ]
    return routes[index](p, data, inputs)
