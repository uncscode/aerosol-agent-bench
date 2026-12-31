"""Seeded Particula challenges with independent scalar oracles and API smokes.

All measurements are synthetic. Only the native solvers import Particula.
"""

import math
import random
from math import exp, log, pi, sqrt

TITLES = [
    "Brownian and shear collision crossover",
    "Separate chamber deposition from ventilation",
    "Predict CCN sensitivity to external mixing",
    "Allocate a finite vapor pulse across modes",
    "Recover growth from nucleation survival",
    "Size-selective fallout beyond Stokes flow",
    "Distinguish coating histories by mixing state",
    "Retrieve two aerosol modes from extinction",
    "Close a curved droplet vapor budget",
    "Infer charge fractions from scavenging",
]

KERNELS = [
    [
        "get_brownian_kernel_via_system_state",
        "get_turbulent_shear_kernel_st1956_via_system_state",
        "get_coagulation_loss_rate_discrete",
    ],
    ["get_rectangle_wall_loss_coefficient", "get_volume_dilution_coefficient"],
    [
        "get_kappa_kohler_critical_saturation_ratio",
        "get_kappa_kohler_critical_dry_diameter",
    ],
    [
        "get_vapor_transition_correction",
        "get_first_order_mass_transport_k",
        "get_mass_transfer_of_single_species",
    ],
    ["get_nucleation_survival_probability"],
    ["get_particle_settling_velocity_with_drag", "get_particle_reynolds_number"],
    ["get_mixing_state_index"],
    ["get_mie_efficiencies"],
    ["get_ideal_activity_molar", "get_kelvin_radius", "get_kelvin_term"],
    [
        "get_coulomb_enhancement_ratio",
        "get_coulomb_continuum_limit",
        "get_coulomb_kinetic_limit",
    ],
]

_R = 8.31446261815324


def _root(f, lo, hi):
    """Bisection for the reference equations, with physical brackets."""
    left = f(lo)
    if left * f(hi) >= 0:
        raise ValueError("Root outside the physical interval")
    for _ in range(70):
        mid = (lo + hi) / 2
        if left * f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _collisions(u):
    t, p, density = u(280, 310), u(85000, 101000), u(1050, 1450)
    r = [u(0.25, 0.45) * 1e-6, u(1.4, 2.3) * 1e-6]
    n = [u(1e8, 3e8), u(4e7, 9e7)]
    eps = u(0.03, 0.2)
    air = p * 0.0289644 / (_R * t)
    x = {
        "temperature_K": t,
        "pressure_Pa": p,
        "density_kg_m3": density,
        "air_kg_m3": air,
        "radii_m": r,
        "numbers_m3": n,
        "epsilon_m2_s3": eps,
    }
    mu = 1.716e-5 * (t / 273.15) ** 1.5 * 383.55 / (t + 110.4)
    path = mu / p * sqrt(pi * _R * t / (2 * 0.0289644))
    kt = 1.380649e-23 * t

    def transport(a):
        slip = 1 + path / a * (1.257 + 0.4 * exp(-1.1 * a / path))
        d = kt * slip / (6 * pi * mu * a)
        speed = sqrt(6 * kt / (pi**2 * density * a**3))
        h = 4 * d / (pi * speed * a)
        jump = 2 * a * (((1 + h) ** 3 - (1 + h * h) ** 1.5) / (3 * h) - 1)
        return d, speed, jump

    brown = shear = cross = 0.0
    for i, a in enumerate(r):
        di, ci, gi = transport(a)
        for j in range(i + 1):
            dj, cj, gj = transport(r[j])
            s = a + r[j]
            weight = n[i] * n[j] / (2 if i == j else 1)
            # Diffusive and ballistic resistances in series.
            b = weight / (
                1 / (4 * pi * (di + dj) * (s + math.hypot(gi, gj)))
                + 1 / (pi * s * s * math.hypot(ci, cj))
            )
            sh = weight * sqrt(8 * pi * eps * air / (15 * mu)) * s**3
            brown += b
            shear += sh
            if i != j:
                cross += b + sh
    return (
        (
            "Use Fuchs transition-regime Brownian and Saffman–Turner (1956) "
            "shear kernels additively for two monodisperse spherical modes with "
            "unit sticking and numbers_m3 particles per m³ in each mode. "
            "Use air_kg_m3 for shear and density_kg_m3 for material. "
            "Use Sutherland viscosity (1.716e-5 Pa s at 273.15 K, S=110.4 K), "
            "air path λ=(μ/P)√(πRT/(2M)), M=0.0289644 kg/mol, Cunningham "
            "constants 1.257, 0.4 and 1.1 with Kn=λ/r. Use particle jump length "
            "8D/(π mean thermal speed), combining overshoots and thermal speeds "
            "in quadrature. Ignore gravity and all other processes. Using "
            "discrete coagulation losses, report initial binary events_m3_s "
            "(events per m³ per s), the unlike-mode fraction cross_fraction, and "
            "the dissipation crossover_m2_s3 giving equal total event rates from "
            "each mechanism at fixed populations. Explain the pair-counting check."
        ),
        x,
        {
            "events_m3_s": brown + shear,
            "cross_fraction": cross / (brown + shear),
            "crossover_m2_s3": eps * (brown / shear) ** 2,
        },
    )


def _native_collisions(x):
    import numpy as np
    from particula import dynamics as d

    r = np.array(x["radii_m"])
    n = np.array(x["numbers_m3"])
    mass = 4 * pi / 3 * r**3 * x["density_kg_m3"]
    brown = d.get_brownian_kernel_via_system_state(
        r, mass, x["temperature_K"], x["pressure_Pa"]
    )
    shear = d.get_turbulent_shear_kernel_st1956_via_system_state(
        r, x["epsilon_m2_s3"], x["temperature_K"], x["air_kg_m3"]
    )
    kernel = brown + shear
    total = d.get_coagulation_loss_rate_discrete(n, kernel).sum() / 2
    return {
        "events_m3_s": total,
        "cross_fraction": n.prod() * kernel[0, 1] / total,
        "crossover_m2_s3": x["epsilon_m2_s3"]
        * ((n @ brown @ n) / (n @ shear @ n)) ** 2,
    }


def _chamber(u):
    length, width, height = u(1.5, 3), u(1.2, 2), u(1.5, 2.5)
    eddy, flow, duration = u(0.8, 4), u(0.0004, 0.001), u(850, 1600)
    diffusion = [u(3e-9, 8e-9), u(1e-11, 3e-11), u(1e-10, 4e-10)]
    speed = [u(1e-8, 4e-8), u(8e-5, 2e-4), u(4e-6, 1e-5)]
    dilution = flow / (length * width * height)
    rates = []
    for d, v in zip(diffusion, speed):
        w = 4 * sqrt(eddy * d) / pi
        rates.append(
            w * (length + width) / (length * width) + v / height / math.tanh(v / w)
        )
    survival = [exp(-duration * (k + dilution)) for k in rates]
    x = {
        "dimensions_m": [length, width, height],
        "diffusion_m2_s": diffusion,
        "settling_m_s": speed,
        "duration_s": duration,
        "observed_fractions": survival[:2],
    }
    return (
        (
            "A perfectly mixed rectangular chamber (length, width, height) has "
            "constant balanced clean-air exchange and rectangular wall loss. "
            "For eddy parameter E and diffusivity D, use w=4√(ED)/π. The wall "
            "rate is w(1/L+1/W)+v coth(v/w)/H for settling speed v. "
            "Each independent tracer has prescribed diffusivity and downward "
            "settling speed in matching order. Infer the common wall eddy parameter "
            "eddy_s_inv (0.1–10 s⁻¹) and inflow flow_m3_s from the first two "
            "tracers' surviving number fractions at duration_s. Assume continuous "
            "first-order decay. Predict the third tracer's surviving fraction "
            "survival and fraction of initial number deposited on walls including "
            "the floor and ceiling (wall_fraction). Quantify the balance lost to ventilation."
        ),
        x,
        {
            "eddy_s_inv": eddy,
            "flow_m3_s": flow,
            "survival": survival[2],
            "wall_fraction": (1 - survival[2]) * rates[2] / (rates[2] + dilution),
        },
    )


def _native_chamber(x):
    import numpy as np
    from particula import dynamics as d
    from scipy.optimize import brentq

    dims = tuple(x["dimensions_m"])

    def wall(k):
        return d.get_rectangle_wall_loss_coefficient(
            k, np.array(x["diffusion_m2_s"]), np.array(x["settling_m_s"]), dims
        )

    duration = x["duration_s"]
    measured = -np.log(x["observed_fractions"]) / duration
    eddy = brentq(lambda k: np.diff(wall(k))[0] - np.diff(measured)[0], 0.1, 10)
    rates = wall(eddy)
    volume = math.prod(dims)
    flow = (measured[0] - rates[0]) * volume
    total = rates[2] + d.get_volume_dilution_coefficient(volume, flow)
    return {
        "eddy_s_inv": eddy,
        "flow_m3_s": flow,
        "survival": exp(-total * duration),
        "wall_fraction": -math.expm1(-total * duration) * rates[2] / total,
    }


def _activation(u):
    soluble, weak, fraction = u(0.5, 0.7), u(0.025, 0.07), u(0.2, 0.75)
    mixed = fraction * soluble + (1 - fraction) * weak
    a, dry = u(1.95e-9, 2.25e-9), u(45e-9, 90e-9)
    median, gsd, setting = u(75e-9, 120e-9), u(1.45, 1.8), u(0.002, 0.004)

    def peak(d, k):
        # Stationarity of log S versus wet/dry diameter ratio.
        g = _root(lambda g: a * (g**3 - 1) * (g**3 - 1 + k) - 3 * k * d * g**4, 1, 100)
        return exp(a / (d * g)) / (1 + k / (g**3 - 1))

    def activated(k):
        threshold = _root(lambda d: peak(d, k) - 1 - setting, 5e-9, 500e-9)
        tail = math.erfc(log(threshold / median) / (sqrt(2) * log(gsd))) / 2
        return threshold, tail

    threshold, internal = activated(mixed)
    external = fraction * activated(soluble)[1] + (1 - fraction) * activated(weak)[1]
    x = {
        "kappa_a": soluble,
        "kappa_b": weak,
        "calibration_dry_m": dry,
        "critical_ratio": peak(dry, mixed),
        "kelvin_diameter_m": a,
        "median_dry_m": median,
        "geometric_sd": gsd,
        "supersaturation_fraction": setting,
    }
    return (
        (
            "Internally mixed A/B particles have one composition and dry-volume "
            "weighted κ. Infer A's dry volume fraction fraction_a from the measured "
            "critical water saturation ratio at calibration_dry_m diameter. Use "
            "the full equilibrium κ-Köhler maximum with the supplied diameter-based "
            "Kelvin length. At the second setting (fractional supersaturation) find "
            "the internal mixture's critical dry diameter cutoff_m and activated "
            "number fraction internal_fraction for an untruncated lognormal dry "
            "diameter distribution. Predict external_fraction if A and B instead "
            "form pure particles with the same normalized size distribution for "
            "each, preserving both bulk dry volumes. Quantify the mixing effect."
        ),
        x,
        {
            "fraction_a": fraction,
            "cutoff_m": threshold,
            "internal_fraction": internal,
            "external_fraction": external,
        },
    )


def _native_activation(x):
    from particula import particles as p
    from scipy.optimize import brentq
    from scipy.stats import lognorm

    a = x["kelvin_diameter_m"]

    def peak(k):
        return p.get_kappa_kohler_critical_saturation_ratio(
            k, x["calibration_dry_m"], a
        )

    ka, kb = x["kappa_a"], x["kappa_b"]
    k = brentq(lambda k: peak(k)[0] - x["critical_ratio"], kb, ka)
    fraction = (k - kb) / (ka - kb)
    cutoffs = p.get_kappa_kohler_critical_dry_diameter(
        [k, ka, kb], 1 + x["supersaturation_fraction"], a
    )
    tail = lognorm.sf(cutoffs, log(x["geometric_sd"]), scale=x["median_dry_m"])
    return {
        "fraction_a": fraction,
        "cutoff_m": cutoffs[0],
        "internal_fraction": tail[0],
        "external_fraction": fraction * tail[1] + (1 - fraction) * tail[2],
    }


def _pulse(u):
    radii = [u(35e-9, 50e-9), u(85e-9, 120e-9), u(240e-9, 300e-9)]
    n = [u(1e10, 2e10), u(3e9, 5e9), u(4e8, 8e8)]
    gas, donor = u(1e-9, 2e-9), u(5e-21, 1.5e-20)
    surface = [3 * gas, u(0.1, 0.3) * gas, u(0.4, 0.6) * gas]
    path, alpha, diff, dt = u(70e-9, 95e-9), u(0.4, 0.9), u(6e-6, 9e-6), u(800, 1200)
    x = {
        "radii_m": radii,
        "numbers_m3": n,
        "gas_kg_m3": gas,
        "equilibrium_kg_m3": surface,
        "initial_kg_each": [donor, u(1e-20, 5e-20), u(1e-18, 3e-18)],
        "mean_free_path_m": path,
        "accommodation": alpha,
        "diffusivity_m2_s": diff,
        "step_s": dt,
    }
    requests = []
    for r, count, eq in zip(radii, n, surface):
        kn = path / r
        resistance = 1 + 4 * kn / (3 * alpha) - (1 - 0.283 / 0.75) * kn / (1 + kn)
        requests.append(dt * 4 * pi * r * diff * count * (gas - eq) / resistance)
    release = min(-requests[0], donor * n[0])
    scale = min(1.0, (gas + release) / sum(requests[1:]))
    return (
        (
            "Audit one deliberately long, frozen-rate, single-vapor "
            "mass transfer step in a closed box. Entries are ordered donor, fine "
            "receiver, coarse receiver, with number concentrations per m³. "
            "Inert cores are excluded from initial_kg_each "
            "(transferable mass per particle). Hold radii and surface equilibrium "
            "gas concentrations fixed. For Kn=mean free path/radius and "
            "accommodation α use transition factor 0.75α(1+Kn)/"
            "(Kn²+Kn+0.283αKn+0.75α) on continuum diffusion to each sphere. "
            "Limit evaporation to donor inventory, then scale all receiver demands "
            "proportionally if they exceed initial gas plus actual release. "
            "Report positive donor release_kg_m3, fine_gain_kg_m3, coarse_gain_kg_m3 "
            "and the common realized/requested condensation ratio scale. Quantify "
            "the final gas budget and explain why the raw rates cannot be applied directly."
        ),
        x,
        {
            "release_kg_m3": release,
            "fine_gain_kg_m3": scale * requests[1],
            "coarse_gain_kg_m3": scale * requests[2],
            "scale": scale,
        },
    )


def _native_pulse(x):
    import numpy as np
    from particula import dynamics as d
    from particula import particles as p

    r, n = np.array(x["radii_m"]), np.array(x["numbers_m3"])
    trans = p.get_vapor_transition_correction(
        x["mean_free_path_m"] / r, x["accommodation"]
    )
    transport = d.get_first_order_mass_transport_k(r, trans, x["diffusivity_m2_s"])
    rates = transport * (x["gas_kg_m3"] - np.array(x["equilibrium_kg_m3"]))
    change = d.get_mass_transfer_of_single_species(
        rates,
        x["step_s"],
        np.array([x["gas_kg_m3"]]),
        np.array(x["initial_kg_each"]),
        n,
    )
    return {
        "release_kg_m3": -change[0],
        "fine_gain_kg_m3": change[1],
        "coarse_gain_kg_m3": change[2],
        "scale": change[1] / (n[1] * rates[1] * x["step_s"]),
    }


def _survival(u):
    diam = [1.6e-9, 2.5e-9, 4e-9, 7e-9, 12e-9]
    sink = [u(0.0009, 0.0015) * f for f in (1, 0.58, 0.3, 0.14, 0.08)]
    growth = [u(0.7e-12, 1.2e-12) * f for f in (1, 0.8, 1.3, 1.5, 1.1)]
    scale, source = u(0.75, 1.6), u(1e6, 8e6)

    # Integrate a D^b exactly on each interval in diameter.
    def hazard(i):
        ratio = diam[i + 1] / diam[i]
        h0 = sink[i] / growth[i]
        power = log(sink[i + 1] / growth[i + 1] / h0) / log(ratio) + 1
        integral = math.expm1(power * log(ratio)) / power if power else log(ratio)
        return diam[i] * h0 * integral / scale

    early, late = hazard(0) + hazard(1), hazard(2) + hazard(3)
    final = source * exp(-early - late)
    x = {
        "diameter_m": diam,
        "sink_s_inv": sink,
        "nominal_growth_m_s": growth,
        "entry_flux_m3_s": source,
        "exit_flux_m3_s": final,
    }
    return (
        (
            "At steady state clusters grow monotonically from 1.6e-9 to 1.2e-8 m "
            "diameter with coagulation as the only sink. Entry and exit fluxes "
            "are particles per m³ per s. True diameter growth is one constant "
            "multiple of the nominal profile. Use first-order nucleation survival "
            "with piecewise power-law interpolation of sink/growth in diameter. "
            "Infer growth_multiplier, fraction reaching 4e-9 m survival_intermediate and "
            "the new 1.2e-8 m flux improved_flux_m3_s if growth doubles only from "
            "4e-9 to 1.2e-8 m (split the integral at 4e-9 m, no smoothing across the step). "
            "Explain quantitatively which interval contributes more cumulative hazard."
        ),
        x,
        {
            "growth_multiplier": scale,
            "survival_intermediate": exp(-early),
            "improved_flux_m3_s": source * exp(-early - late / 2),
        },
    )


def _native_survival(x):
    import numpy as np
    from particula.dynamics import get_nucleation_survival_probability
    from scipy.optimize import brentq

    def survive(factor, span=slice(None)):
        return get_nucleation_survival_probability(
            x["diameter_m"][span],
            x["sink_s_inv"][span],
            np.array(x["nominal_growth_m_s"][span]) * factor,
        )

    source = x["entry_flux_m3_s"]
    factor = brentq(lambda a: survive(a) - x["exit_flux_m3_s"] / source, 0.05, 10)
    early = survive(factor, slice(0, 3))
    return {
        "growth_multiplier": factor,
        "survival_intermediate": early,
        "improved_flux_m3_s": source * early * survive(2 * factor, slice(2, None)),
    }


def _fallout(u):
    rho, air, mu = u(1350, 2600), u(1.05, 1.25), u(1.75e-5, 1.9e-5)
    r, speed = u(35e-6, 65e-6), u(0.35, 0.8)
    median, gsd = u(22e-6, 35e-6), u(1.4, 1.65)

    def balance(a, v):
        re = 2 * a * air * v / mu
        return 4 * pi * a**3 * rho * 9.80665 / 3 - 6 * pi * mu * a * v * (
            1 + 0.15 * re**0.687
        )

    measured = _root(lambda v: balance(r, v), 0, 10)
    cutoff = _root(lambda a: balance(a, speed), 10e-6, 150e-6)
    # Weighting lognormal number by r^3 shifts the log mean by 3 sigma^2.
    sigma = log(gsd)

    def tail(a):
        return math.erfc((log(a / median) - 3 * sigma**2) / (sqrt(2) * sigma))

    fraction = (tail(cutoff) - tail(150e-6)) / (tail(10e-6) - tail(150e-6))
    x = {
        "air_kg_m3": air,
        "viscosity_Pa_s": mu,
        "calibration_radius_m": r,
        "terminal_m_s": measured,
        "height_m": 10 * speed,
        "exposure_s": 10.0,
        "median_radius_m": median,
        "geometric_sd": gsd,
    }
    return (
        (
            "Infer common spherical dust density density_kg_m3 from the calibration "
            "terminal speed and radius. Use dense-particle Schiller–Naumann "
            "drag model with unit slip and shape factors, g=9.80665 m/s² and no "
            "buoyancy. A sheet of particles starts at height_m at terminal speed "
            "in still air. Find the minimum radius cutoff_m reaching the floor by "
            "exposure_s, its particle Reynolds number reynolds and the deposited "
            "mass_fraction. The number distribution is lognormal in radius with "
            "the supplied pre-truncation parameters, restricted to 1e-5 to 1.5e-4 m. "
            "Quantify the effect of finite Reynolds number on the cutoff speed."
        ),
        x,
        {
            "density_kg_m3": rho,
            "cutoff_m": cutoff,
            "reynolds": 2 * air * cutoff * speed / mu,
            "mass_fraction": fraction,
        },
    )


def _native_fallout(x):
    from particula import particles as p
    from scipy.integrate import quad
    from scipy.optimize import brentq

    air, mu = x["air_kg_m3"], x["viscosity_Pa_s"]

    def velocity(a, rho):
        return float(
            p.get_particle_settling_velocity_with_drag(
                a, rho, air, mu, 1.0, drag_model="schiller_naumann_dense"
            )
        )

    rho = brentq(
        lambda d: velocity(x["calibration_radius_m"], d) - x["terminal_m_s"], 500, 4000
    )
    speed = x["height_m"] / x["exposure_s"]
    radius = brentq(lambda a: velocity(a, rho) - speed, 10e-6, 150e-6, xtol=1e-16)
    re = p.get_particle_reynolds_number(radius, speed, mu / air)

    def mass(a_um):
        z = log(a_um * 1e-6 / x["median_radius_m"]) / log(x["geometric_sd"])
        return a_um**2 * exp(-z * z / 2)

    fraction = quad(mass, radius * 1e6, 150)[0] / quad(mass, 10, 150)[0]
    return {
        "density_kg_m3": rho,
        "cutoff_m": radius,
        "reynolds": re,
        "mass_fraction": fraction,
    }


def _mixing(u):
    r = [u(25e-9, 45e-9), u(65e-9, 85e-9), u(135e-9, 165e-9)]
    n = [u(8e9, 2e10), u(2e9, 5e9), u(3e8, 7e8)]
    dose = u(0.3, 0.75)
    x = {"radii_m": r, "numbers_m3": n, "coating_to_core_mass": dose}

    def normalized(power):
        weights = [count * a**power for a, count in zip(r, n)]
        return [w / sum(weights) for w in weights]

    cores = normalized(3)

    def entropy(fractions):
        return -sum(p * log(p) for p in fractions)

    bulk = exp(entropy([v / (1 + dose) for v in [*cores, dose]]))

    def index(power):
        mean = 0
        for core, share in zip(cores, normalized(power)):
            coat = dose * share
            total = core + coat
            mean += total * entropy([core / total, coat / total]) / (1 + dose)
        return math.expm1(mean) / (bulk - 1)

    return (
        (
            "Three monodisperse spherical modes each contain a different pure "
            "core species of equal material density. Add a fourth species with "
            "total mass coating_to_core_mass times total core mass. No particle "
            "number changes. Compare two allocations of this same dose, per "
            "particle proportional to initial surface area or to core mass. "
            "Report bulk_diversity (exp of natural-log Shannon entropy of bulk "
            "species mass fractions) and Riemer–West mass-weighted mixing state "
            "indices area_index and mass_index. Account for mode multiplicities. "
            "Explain quantitatively why equal bulk composition can hide different mixing."
        ),
        x,
        {"bulk_diversity": bulk, "area_index": index(2), "mass_index": index(3)},
    )


def _native_mixing(x):
    import numpy as np
    from particula import particles as p
    from scipy.stats import entropy

    r, n = np.array(x["radii_m"]), np.array(x["numbers_m3"])
    cores = np.diag(n * r**3)
    dose = cores.sum() * x["coating_to_core_mass"]

    def matrix(w):
        # Each row combines identical particles without changing row fractions.
        return np.column_stack([cores, dose * w / w.sum()])

    area = matrix(n * r * r)
    mass = matrix(cores.sum(axis=1))
    return {
        "bulk_diversity": exp(entropy(area.sum(axis=0))),
        "area_index": p.get_mixing_state_index(area),
        "mass_index": p.get_mixing_state_index(mass),
    }


def _sphere(r, wavelength, m):
    """Direct Riccati–Bessel series for extinction and scattering areas.

    Here 0.4 < x < 5, so 24 multipoles more than cover the scattering tail.
    Particula instead uses a continued fraction for logarithmic derivatives.
    """
    from scipy.special import spherical_jn, spherical_yn

    x = 2 * pi * r / wavelength
    z = m * x
    ext = sca = 0.0

    def riccati(f, order, t):
        val = f(order, t)
        return t * val, val + t * f(order, t, derivative=True)

    for n in range(1, 25):
        a, ap = riccati(spherical_jn, n, x)
        b, bp = riccati(spherical_jn, n, z)
        c, cp = riccati(spherical_yn, n, x)
        h, hp = a + 1j * c, ap + 1j * cp
        electric = (m * b * ap - a * bp) / (m * b * hp - h * bp)
        magnetic = (b * ap - m * a * bp) / (b * hp - m * h * bp)
        ext += (2 * n + 1) * (electric + magnetic).real
        sca += (2 * n + 1) * (abs(electric) ** 2 + abs(magnetic) ** 2)
    scale = wavelength**2 / (2 * pi)
    return float(ext * scale), float(sca * scale)


def _optics(u):
    radii = [u(60e-9, 82e-9), u(245e-9, 320e-9)]
    waves = [450e-9, 850e-9, 550e-9]
    m = complex(u(1.45, 1.56), u(0.008, 0.035))
    fine, coarse = u(2e9, 6e9), u(2e7, 5e7)
    spectra = []
    for wave in waves:
        (ef, sf), (ec, sc) = [_sphere(r, wave, m) for r in radii]
        spectra.append((ef * fine + ec * coarse, sf * fine + sc * coarse))
    ext, sca = spectra[-1]
    x = {
        "radii_m": radii,
        "wavelengths_m": waves,
        "index_real": m.real,
        "index_imag": m.imag,
        "measured_extinction_m_inv": [e for e, _ in spectra[:2]],
    }
    return (
        (
            "A dilute external mixture contains two monodisperse modes of "
            "homogeneous spheres in a nonabsorbing medium of index 1. Both have "
            "the same constant complex index index_real + i index_imag. Use "
            "Mie efficiencies and independent scattering. Invert the "
            "two extinction coefficients (m⁻¹, first two vacuum wavelengths in "
            "order) for fine_m3 and coarse_m3 (number per m³, smaller and larger "
            "radius respectively). At the third wavelength predict extinction_m_inv "
            "and single-scattering albedo albedo. Quantify how the modes' relative "
            "extinction contributions change between the measured wavelengths."
        ),
        x,
        {
            "fine_m3": fine,
            "coarse_m3": coarse,
            "extinction_m_inv": ext,
            "albedo": sca / ext,
        },
    )


def _native_optics(x):
    import numpy as np
    from particula.optics import get_mie_efficiencies

    r = np.array(x["radii_m"])
    q = get_mie_efficiencies(
        r,
        np.array(x["wavelengths_m"])[:, None],
        complex(x["index_real"], x["index_imag"]),
    )
    area = pi * r**2
    numbers = np.linalg.solve(q.extinction[:2] * area, x["measured_extinction_m_inv"])
    ext = (area * numbers) @ q.extinction[2]
    return {
        "fine_m3": numbers[0],
        "coarse_m3": numbers[1],
        "extinction_m_inv": ext,
        "albedo": (area * numbers) @ q.scattering[2] / ext,
    }


def _equilibrium(u):
    r, n, rho = u(12e-9, 20e-9), u(3e11, 8e11), u(1100, 1400)
    t, sigma = u(285, 305), u(0.023, 0.04)
    mc, mv = u(0.13, 0.22), u(0.1, 0.18)
    core = 4 * pi * r**3 * rho * n / 3
    total, saturation = u(0.5, 1.6) * core, u(0.4, 2) * core
    x = {
        "dry_radius_m": r,
        "number_m3": n,
        "density_kg_m3": rho,
        "temperature_K": t,
        "tension_N_m": sigma,
        "core_kg_mol": mc,
        "vapor_kg_mol": mv,
        "volatile_kg_m3": total,
        "pure_pressure_Pa": saturation * _R * t / mv,
    }
    kelvin = 2 * sigma * mv / (rho * _R * t)

    # Parameterize by condensed volatile mass per unit core mass.
    def residual(q):
        radius = r * (1 + q) ** (1 / 3)
        return total - core * q - saturation * exp(kelvin / radius) * q / (q + mv / mc)

    q = _root(residual, 0, total / core)
    # Flat-interface mass balance has a quadratic solution.
    b = core * mv / mc + saturation - total
    flat = (sqrt(b * b + 4 * core * total * mv / mc) - b) / (2 * core)
    return (
        (
            "A closed isothermal box contains identical nonvolatile liquid cores "
            "and a fixed total volatile inventory volatile_kg_m3 (gas plus liquid). "
            "Both components have the same density, additive volumes and ideal "
            "molar activities. All particles grow equally. With ideal gas and "
            "constant surface tension, solve for equilibrium using Raoult's law "
            "with the Kelvin correction at the evolving wet radius. Report the "
            "condensed volatile fraction condensed_fraction, wet_radius_m and "
            "gas_kg_m3. Also report the condensed fraction flat_fraction for a "
            "second equilibrium with curvature suppressed. Explain the sign and magnitude of the "
            "curvature effect and check the volatile mass balance."
        ),
        x,
        {
            "condensed_fraction": core * q / total,
            "wet_radius_m": r * (1 + q) ** (1 / 3),
            "gas_kg_m3": total - core * q,
            "flat_fraction": core * flat / total,
        },
    )


def _native_equilibrium(x):
    import numpy as np
    from particula import gas
    from particula import particles as p
    from scipy.optimize import brentq

    t, rho = x["temperature_K"], x["density_kg_m3"]
    n, total = x["number_m3"], x["volatile_kg_m3"]
    masses = np.array([x["core_kg_mol"], x["vapor_kg_mol"]])
    core = rho * 4 * pi / 3 * x["dry_radius_m"] ** 3
    length = p.get_kelvin_radius(x["tension_N_m"], rho, masses[1], t)

    def radius(f):
        return np.cbrt(3 * (core + total * f / n) / (4 * pi * rho))

    def residual(f, k):
        activity = p.get_ideal_activity_molar(np.array([core, total * f / n]), masses)[
            1
        ]
        pressure = gas.get_partial_pressure(total * (1 - f), masses[1], t)
        return pressure - x["pure_pressure_Pa"] * activity * p.get_kelvin_term(
            radius(f), k
        )

    f = brentq(residual, 0, 1, args=(length,))
    return {
        "condensed_fraction": f,
        "wet_radius_m": radius(f),
        "gas_kg_m3": total * (1 - f),
        "flat_fraction": brentq(residual, 0, 1, args=(0.0,)),
    }


def _charge(u):
    t, r, collector = u(285, 305), u(140e-9, 190e-9), u(220e-9, 300e-9)
    positive, negative = u(0.12, 0.32), u(0.35, 0.55)
    neutral = 1 - positive - negative
    strength = (
        12
        * (1.602176634e-19) ** 2
        / (4 * pi * 8.8541878188e-12 * 1.000530569 * (r + collector) * 1.380649e-23 * t)
    )
    repel = strength / math.expm1(strength)
    attract = strength + repel
    kinetic = neutral + positive * exp(-strength) + negative * (1 + strength)
    x = {
        "temperature_K": t,
        "particle_radius_m": r,
        "collector_radius_m": collector,
        "plus_enhancement": neutral + positive * repel + negative * attract,
        "minus_enhancement": neutral + positive * attract + negative * repel,
    }
    return (
        (
            "Monodisperse test particles have charges +4e, 0 or −4e. A synthetic "
            "scavenging experiment gives ensemble continuum-limit rate ratios "
            "relative to neutral collisions with +3e (plus_enhancement) and −3e "
            "(minus_enhancement) collectors. Use the signed Coulomb contact "
            "potential, relative air permittivity 1.000530569 and continuum and kinetic "
            "limiting factors. Within each limit the uncharged kernel is common "
            "to all pairs. Ignore image forces and charge evolution. Infer number "
            "fractions positive_fraction and negative_fraction, then predict for "
            "a +3e collector the ensemble kinetic-limit ratio kinetic_ratio and "
            "fraction of its kinetic-limit events capturing negative particles "
            "negative_event_fraction. Quantify the selection bias relative to "
            "their abundance. Treat these as limiting models, with no interpolation."
        ),
        x,
        {
            "positive_fraction": positive,
            "negative_fraction": negative,
            "kinetic_ratio": kinetic,
            "negative_event_fraction": negative * (1 + strength) / kinetic,
        },
    )


def _native_charge(x):
    import numpy as np
    from particula import particles as p

    r = np.array([x["particle_radius_m"]] * 3 + [x["collector_radius_m"]] * 2)
    potential = p.get_coulomb_enhancement_ratio(
        r, np.array([4, 0, -4, 3, -3]), x["temperature_K"]
    )[3:, :3]
    continuum = p.get_coulomb_continuum_limit(potential)
    weights = np.linalg.solve(
        np.vstack([continuum, np.ones(3)]),
        [x["plus_enhancement"], x["minus_enhancement"], 1],
    )
    events = weights * p.get_coulomb_kinetic_limit(potential[0])
    return {
        "positive_fraction": weights[0],
        "negative_fraction": weights[2],
        "kinetic_ratio": events.sum(),
        "negative_event_fraction": events[2] / events.sum(),
    }


_BUILDERS = (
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
_SOLVERS = (
    _native_collisions,
    _native_chamber,
    _native_activation,
    _native_pulse,
    _native_survival,
    _native_fallout,
    _native_mixing,
    _native_optics,
    _native_equilibrium,
    _native_charge,
)


def build(index: int, seed: int) -> tuple[str, dict, dict[str, float]]:
    """Generate one synthetic problem and its independent reference answer."""
    if not 0 <= index < len(_BUILDERS):
        raise IndexError(index)
    return _BUILDERS[index](random.Random(seed).uniform)


def native(index: int, inputs: dict) -> dict[str, float]:
    """Solve a problem from its public inputs with installed Particula APIs."""
    if not 0 <= index < len(_SOLVERS):
        raise IndexError(index)
    return {k: float(v) for k, v in _SOLVERS[index](inputs).items()}
