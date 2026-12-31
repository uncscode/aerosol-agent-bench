"""Seeded PySDM process problems. Only native smoke calculations need PySDM."""

from math import exp, expm1, log, log1p, pi, sqrt
from random import Random

TITLES = [
    "Infer hygroscopicity and locate the Köhler maximum",
    "Retrieve accommodation from condensational growth",
    "Infer updraft from size-selective fallout",
    "Reconstruct a coalescence step from projected area",
    "Condition immersion freezing on prior cooling",
    "Recover a homogeneous freezing exposure",
    "Retrieve water path in a patchy cloud",
    "Separate two stages of isotopic rainout",
    "Integrate a mixed-phase cloud across freezing limits",
    "Locate saturation in a hydrostatic ascent",
]

KERNELS = [
    ["RH_eq", "r_cr"],
    ["lambdaD", "D", "Fk", "Fd", "r_dr_dt"],
    ["v_term"],
    ["v_term", "liquid_liquid"],
    ["cdf"],
    ["j_hom"],
    ["tau", "albedo"],
    ["alpha_l_18O", "alpha_l_2H", "R_over_R0"],
    ["liquid_fraction"],
    ["p_of_z_assuming_const_th_and_initial_water_vapour_mixing_ratio", "pvs_water"],
]

# SI values fixed for reproducibility against PySDM 3.2's default constants.
_RV = 461.523055858115
_RD = 287.0421396862956
_WATER = f"Use liquid density 1000 kg/m³ and Rv={_RV} J/(kg K). "


def _activation(u):
    dry = u(24e-9, 55e-9)
    temp = u(278, 295)
    growth = u(1.35, 1.75)
    kappa = u(0.18, 0.55)
    kelvin = 2 * 0.072 / (_RV * temp * 1000)
    humidity = exp(kelvin / (dry * growth)) / (1 + kappa / (growth**3 - 1))

    # Zero of d ln(RH_eq)/d(growth factor), cleared of denominators.
    lo, hi = 1.0, 30.0
    for _ in range(80):
        g = (lo + hi) / 2
        sol = g**3 - 1
        if 3 * kappa * g**4 > kelvin / dry * sol * (sol + kappa):
            lo = g
        else:
            hi = g
    critical = dry * g
    peak = expm1(kelvin / critical - log1p(kappa / sol))
    leading = sqrt(3 * kappa * dry**3 / kelvin)
    return (
        _WATER + "A soluble sphere of dry radius dry_m (m) has equilibrium wet/dry "
        "radius ratio growth at T_K and RH (fraction). For wet and dry radii r "
        "and d in metres, use the full κ-Köhler curve "
        "RH(r) = exp(A/r) (r³-d³)/(r³-d³+kappa d³), with A = 2σ/(ρ Rv T), "
        "liquid density ρ and surface tension σ = 0.072 N/m. "
        "Infer kappa, then find the maximum of the full equilibrium RH curve "
        "above the dry radius at the same temperature. Report critical_m (wet "
        "radius in m), supersaturation (peak RH minus 1) and leading_bias_fraction "
        "= sqrt(3 kappa d³/A) / critical_m - 1. Explain quantitatively why the "
        "leading approximation alone is insufficient.",
        {"dry_m": dry, "T_K": temp, "growth": growth, "RH": humidity},
        {
            "kappa": kappa,
            "critical_m": critical,
            "supersaturation": peak,
            "leading_bias_fraction": leading / critical - 1,
        },
    )


def _native_activation(x, c):
    from PySDM.physics.hygroscopicity import KappaKoehler as law
    from scipy.optimize import brentq

    dry = x["dry_m"]

    def rh(r, kp):
        return law.RH_eq(c, r, x["T_K"], kp, dry**3, 0.072)

    kp = brentq(lambda k: rh(x["growth"] * dry, k) - x["RH"], 0, 1)
    lead = law.r_cr(c, kp, dry**3, x["T_K"], 0.072)
    # A five-point slope resolves even the small leading-term radius bias.
    h = lead * 0.002

    def slope(r):
        return 8 * (rh(r + h, kp) - rh(r - h, kp)) - (
            rh(r + 2 * h, kp) - rh(r - 2 * h, kp)
        )

    peak = brentq(slope, lead / 2, 2 * lead, xtol=lead * 1e-12)
    return {
        "kappa": kp,
        "critical_m": peak,
        "supersaturation": rh(peak, kp) - 1,
        "leading_bias_fraction": lead / peak - 1,
    }


def _growth(u):
    r0, r1, r2 = u(1e-6, 2e-6), u(3e-6, 4e-6), u(6e-6, 9e-6)
    alpha = u(0.04, 0.3)
    excess = u(0.003, 0.012)
    temp, diffusivity = 283.15, 2.4e-5
    heat = 1000 * 2.48e6 / (0.025 * temp) * (2.48e6 / (_RV * temp) - 1)
    diffusion = 1000 * _RV * temp / (diffusivity * 1228)
    length = diffusivity / sqrt(2 * _RV * temp)

    def duration(a, b):
        # Integrate r / beta_FS(r) by polynomial division, radii in metres.
        continuum = (heat + diffusion) * (b * b - a * a) / 2
        extra = (4 / (3 * alpha) - 0.623) * length * (b - a)
        extra += 0.623 * length**2 * log((b + length) / (a + length))
        return (continuum + diffusion * extra) / excess

    next_time = duration(r1, r2)
    continuum = (heat + diffusion) * (r2**2 - r1**2) / (2 * excess)
    return (
        _WATER + "At T=283.15 K and RH=1+excess, a drop grows from r0_m to r1_m "
        "in observed_s, then to r2_m (radii in m). Assume planar equilibrium "
        "RH=1 and no ventilation. In SI units, r dr/dt = excess/(H+F), with "
        "H = ρ Lv/(K T) (Lv/(Rv T) - 1) and F = ρ Rv T/(D_eff pvs), where "
        "ρ is liquid density, K=0.025 W/(m K), Lv=2.48e6 J/kg, pvs=1228 Pa. "
        "Apply the Fuchs–Sutugin correction only to D=2.4e-5 m²/s. Set "
        "Kn = D/(r sqrt(2 Rv T)), b = 4/(3 MAC) and "
        "D_eff = D (1+Kn)/(1+(b+0.377) Kn+b Kn²). "
        "Infer the constant mass accommodation coefficient "
        "MAC in [0.01,1] by integrating the growth law. Report MAC, next_s "
        "(r1_m to r2_m only) and delay_fraction = next_s/t_cont - 1, where "
        "t_cont is the time for that same interval with D_eff = D. Explain "
        "the sign using the resistances.",
        {
            "r0_m": r0,
            "r1_m": r1,
            "r2_m": r2,
            "excess": excess,
            "observed_s": duration(r0, r1),
        },
        {
            "MAC": alpha,
            "next_s": next_time,
            "delay_fraction": next_time / continuum - 1,
        },
    )


def _native_growth(x, c):
    from PySDM.physics.diffusion_kinetics import FuchsSutugin as fs
    from PySDM.physics.drop_growth import Mason1971 as law
    from scipy.integrate import quad
    from scipy.optimize import brentq

    heat = law.Fk(c, 283.15, 0.025, 2.48e6)
    length = fs.lambdaD(c, 2.4e-5, 283.15)

    def duration(a, b, mac):
        constants = c._replace(MAC=mac)

        def inverse_rate(r):
            d = fs.D(constants, 2.4e-5, r, length) if mac else 2.4e-5
            fd = law.Fd(c, 283.15, d, 1228)
            return r / law.r_dr_dt(1.0, 1 + x["excess"], heat, fd)

        return quad(inverse_rate, a, b)[0]

    a, b, d = x["r0_m"], x["r1_m"], x["r2_m"]
    mac = brentq(lambda m: duration(a, b, m) - x["observed_s"], 0.01, 1)
    t = duration(b, d, mac)
    return {"MAC": mac, "next_s": t, "delay_fraction": t / duration(b, d, None) - 1}


def _fallout(u):
    radii = [u(16e-6, 23e-6), u(53e-6, 72e-6), u(120e-6, 160e-6), u(730e-6, 910e-6)]
    counts = [10_000_000, 500_000, 30_000, 90]
    depth, time, wind = u(300, 420), u(110, 135), u(0.1, 0.18)
    # In the sampled regime only the middle two classes partially clear the slab.
    weights = [n * r**3 for n, r in zip(counts, radii)]
    fractions = [0, *((8000 * r - wind) * time / depth for r in radii[1:3]), 1]
    loss = sum(w * f for w, f in zip(weights, fractions)) / sum(weights)
    count_loss = sum(n * f for n, f in zip(counts, fractions)) / sum(counts)
    return (
        (
            "Droplets start uniformly distributed in height over a fixed slab of "
            "depth_m. For the four radii r in m in input order, still-air "
            "terminal speeds in m/s are 1.19e8 r², 8000 r, 8000 r and "
            "201 sqrt(r), respectively. Subtract a uniform updraft in [0,0.3] "
            "m/s for downward speeds. Count each bottom crossing once. Ignore top "
            "loss, replenishment and size changes. For the paired initial radii_m "
            "and counts_m3 (number per m³), assume equal-density spheres. "
            "mass_loss is the observed fraction of "
            "initial liquid mass that crossed the bottom by time_s. Infer updraft_m_s, "
            "report number_loss (fraction) and enrichment (mean mass per fallen drop "
            "relative to initial mean). Identify fully cleared and retained classes."
        ),
        {
            "radii_m": radii,
            "counts_m3": counts,
            "depth_m": depth,
            "time_s": time,
            "mass_loss": loss,
        },
        {
            "updraft_m_s": wind,
            "number_loss": count_loss,
            "enrichment": loss / count_loss,
        },
    )


def _native_fallout(x, c):
    import numpy as np
    from PySDM.physics.terminal_velocity import RogersYau
    from scipy.optimize import brentq

    r = np.array(x["radii_m"])
    speeds = RogersYau.v_term(c, r)

    def loss(wind, power):
        cleared = np.clip((speeds - wind) * x["time_s"] / x["depth_m"], 0, 1)
        return np.average(cleared, weights=x["counts_m3"] * r**power)

    w = brentq(lambda wind: loss(wind, 3) - x["mass_loss"], 0, 0.3)
    number = loss(w, 0)
    return {"updraft_m_s": w, "number_loss": number, "enrichment": loss(w, 3) / number}


def _collision(u):
    a, b = u(10e-6, 17e-6), u(60e-6, 85e-6)
    na, nb = u(2e7, 5e7), u(3e4, 7e4)
    eff, dt = u(0.2, 0.7), u(0.3, 0.8)
    speed_gap = 8000 * b - 1.19e8 * a**2
    events = dt * na * nb * eff * pi * (a + b) ** 2 * speed_gap
    area = na * a**2 + nb * b**2
    loss = events * (a**2 + b**2 - (a**3 + b**3) ** (2 / 3)) / area
    return (
        (
            "Two liquid classes of radii a_m and b_m (m) undergo one deterministic "
            "forward Euler coalescence step of dt_s seconds. Use initial number "
            "densities na_m3 and nb_m3 in m⁻³. For these radii, speeds in m/s "
            "are va = 1.19e8 a_m² and vb = 8000 b_m. The collision kernel in m³/s is "
            "efficiency × π (a+b)² |va-vb| with a and b in metres and constant "
            "collection efficiency. Only unlike pairs collide, once per pair "
            "in the rate sum. Mergers conserve liquid volume and produce spheres "
            "that cannot collide again this step. Given the fractional reduction "
            "area_loss in total projected area, infer efficiency. Report events_m3 "
            "(mergers per m³) and final effective radius reff_m in m (third over second "
            "radius moment). Check the limiting class supply and volume budget."
        ),
        {"a_m": a, "b_m": b, "na_m3": na, "nb_m3": nb, "dt_s": dt, "area_loss": loss},
        {
            "efficiency": eff,
            "events_m3": events,
            "reff_m": (na * a**3 + nb * b**3) / (area * (1 - loss)),
        },
    )


def _native_collision(x, c):
    from PySDM.physics.collision_kernel import Geometric
    from PySDM.physics.terminal_velocity import RogersYau
    from scipy.optimize import brentq

    a, b = x["a_m"], x["b_m"]
    na, nb = x["na_m3"], x["nb_m3"]
    va, vb = (RogersYau.v_term(c, r) for r in (a, b))
    merged = (a**3 + b**3) ** (1 / 3)

    def events(e):
        constants = c._replace(KERNEL_GEOMETRIC_collection_efficiency=e)
        return (
            Geometric.liquid_liquid(constants, a, b, va, vb, 0, 0) * na * nb * x["dt_s"]
        )

    def moment(e, order):
        n = events(e)
        return (na - n) * a**order + (nb - n) * b**order + n * merged**order

    e = brentq(lambda e: 1 - moment(e, 2) / moment(0, 2) - x["area_loss"], 0, 1)
    return {
        "efficiency": e,
        "events_m3": events(e),
        "reff_m": moment(e, 3) / moment(e, 2),
    }


def _immersion(u):
    warm, cold = u(250.15, 252.15), u(244.15, 246.15)
    small, large, fraction = u(2e-12, 6e-12), u(45e-12, 90e-12), u(0.2, 0.6)

    def site_density(t):
        return exp(8.934 - 0.517 * (t - 273.15))

    def liquid(t):
        sites = site_density(t)
        return (1 - fraction) * exp(-small * sites) + fraction * exp(-large * sites)

    remaining = liquid(warm)
    conditional = 1 - liquid(cold) / remaining
    mean = small + fraction * (large - small)
    return (
        (
            "Cool a population of dust-containing drops monotonically through warm_K "
            "to cold_K. At temperature T in K the cumulative active site density "
            "is n(T) = exp(8.934 - 0.517 (T - 273.15)) m⁻². A drop of immersed "
            "area A in m² remains liquid with probability exp(-A n(T)). Each drop "
            "has immersed dust area small_m2 or large_m2 in m². Frozen drops never "
            "thaw or draw another threshold. Infer the original large-area number "
            "fraction large_share from the observed cumulative warm_frozen fraction. "
            "Report conditional (fraction of warm survivors freezing by cold_K) and "
            "mean_bias_fraction (cold cumulative frozen fraction using the original mean "
            "area minus that of the true mixture). Explain the sign of this bias."
        ),
        {
            "small_m2": small,
            "large_m2": large,
            "warm_K": warm,
            "cold_K": cold,
            "warm_frozen": 1 - remaining,
        },
        {
            "large_share": fraction,
            "conditional": conditional,
            "mean_bias_fraction": liquid(cold) - exp(-mean * site_density(cold)),
        },
    )


def _native_immersion(x, c):
    from PySDM.physics.freezing_temperature_spectrum import Niemand_et_al_2012

    constants = c._replace(NIEMAND_A=-0.517, NIEMAND_B=8.934)

    def frozen(area, t):
        return Niemand_et_al_2012.cdf(constants, t, area)

    a, b = x["small_m2"], x["large_m2"]
    warm, cold = x["warm_K"], x["cold_K"]
    share = (x["warm_frozen"] - frozen(a, warm)) / (frozen(b, warm) - frozen(a, warm))
    final = (1 - share) * frozen(a, cold) + share * frozen(b, cold)
    proxy = frozen((1 - share) * a + share * b, cold)
    return {
        "large_share": share,
        "conditional": (final - x["warm_frozen"]) / (1 - x["warm_frozen"]),
        "mean_bias_fraction": proxy - final,
    }


def _homogeneous(u):
    a, b, share = u(5e-6, 8e-6), u(11e-6, 15e-6), u(0.08, 0.25)
    first, second = u(0.289, 0.292), u(0.295, 0.298)
    t1, t2 = u(4, 9), u(1, 4)

    def rate(d):
        return 10 ** (-900.7 + d * (8502 + d * (-26924 + 29180 * d)))  # m^-3 s^-1

    dose = (rate(first) * t1 + rate(second) * t2) * 4 * pi / 3
    fa, fb = (-expm1(-dose * r**3) for r in (a, b))
    volume_share = share * b**3 / ((1 - share) * a**3 + share * b**3)
    return (
        (
            "Two classes of equal-density solution droplets with fixed liquid radii "
            "small_m and large_m (m) have initial large-drop number fraction large_share. "
            "At 232 K impose two successive water activity differences relative to "
            "ice (daw1, daw2). At difference d use the homogeneous nucleation "
            "rate J in m⁻³ s⁻¹ given by log10(J) = -900.7 + 8502 d - 26924 d² "
            "+ 29180 d³. Nucleation is Poisson with hazard J V per unfrozen "
            "sphere of volume V in m³. Freezing is "
            "irreversible. Stage one lasts "
            "first_s. From the cumulative fraction small_frozen of the original small "
            "drops frozen by the end, infer stage two duration second_s. Predict final "
            "frozen_number and frozen_mass as fractions of the respective initial "
            "totals. Explain their difference quantitatively."
        ),
        {
            "small_m": a,
            "large_m": b,
            "large_share": share,
            "daw1": first,
            "daw2": second,
            "first_s": t1,
            "small_frozen": fa,
        },
        {
            "second_s": t2,
            "frozen_number": fa + share * (fb - fa),
            "frozen_mass": fa + volume_share * (fb - fa),
        },
    )


def _native_homogeneous(x, c):
    from PySDM.physics.homogeneous_ice_nucleation_rate import Koop2000

    j1, j2 = (Koop2000.j_hom(c, 232.0, x[key]) for key in ("daw1", "daw2"))
    va, vb = (4 * pi / 3 * x[key] ** 3 for key in ("small_m", "large_m"))
    second = (-log1p(-x["small_frozen"]) / va - j1 * x["first_s"]) / j2

    def freeze(v):
        return 1 - exp(-j1 * v * x["first_s"]) * exp(-j2 * v * second)

    w = x["large_share"]
    return {
        "second_s": second,
        "frozen_number": (1 - w) * freeze(va) + w * freeze(vb),
        "frozen_mass": ((1 - w) * va * freeze(va) + w * vb * freeze(vb))
        / ((1 - w) * va + w * vb),
    }


def _optics(u):
    clean, polluted = u(25e6, 60e6), u(220e6, 450e6)
    fraction, depth, path = u(0.25, 0.7), u(250, 480), u(0.06, 0.17)

    def albedo(n):
        column_count = n * depth
        radius = (path / (1000 * 4 * pi / 3 * column_count)) ** (1 / 3)
        tau = 2 * pi * radius**2 * column_count
        return 1 - 2 / (2 + 0.15 * tau)

    def scene(factor):
        return (1 - fraction) * albedo(factor * clean) + fraction * albedo(
            factor * polluted
        )

    obs = scene(1)
    # At constant N and depth the optical thickness scales as LWP^(2/3).
    uniform = albedo(clean + fraction * (polluted - clean))
    ratio = obs / (1 - obs) * (1 - uniform) / uniform
    return (
        (
            "Two independent plane-parallel liquid columns share depth_m and an "
            "unknown common liquid water path in [0.01,0.5] kg/m². Each is vertically "
            "uniform and monodisperse with number concentration clean_m3 or "
            "polluted_m3 (m⁻³). polluted_share is the polluted area fraction. Use "
            "spherical drops of density ρ=1000 kg/m³. For water path L in kg/m² "
            "and drop radius r in metres, optical depth τ = 3 L/(2 ρ r) and "
            "albedo = (1-g) τ/(2+(1-g) τ) with g=0.85. Invert observed "
            "area-mean albedo for path_kg_m2. "
            "Report uniform_bias_fraction (path retrieved with area-mean number "
            "divided by the true path, minus 1) and albedo_gain (absolute mean "
            "albedo increase if both concentrations double at fixed true path). "
            "Explain why averaging number before inversion changes the retrieval."
        ),
        {
            "clean_m3": clean,
            "polluted_m3": polluted,
            "polluted_share": fraction,
            "depth_m": depth,
            "observed": obs,
        },
        {
            "path_kg_m2": path,
            "uniform_bias_fraction": ratio**1.5 - 1,
            "albedo_gain": scene(2) - obs,
        },
    )


def _native_optics(x, c):
    from PySDM.physics.optical_albedo import Bohren1987
    from PySDM.physics.optical_depth import Stephens1978
    from scipy.optimize import brentq

    a, b, w = x["clean_m3"], x["polluted_m3"], x["polluted_share"]

    def albedo(n, path):
        radius = (3 * path / (4 * pi * c.rho_w * x["depth_m"] * n)) ** (1 / 3)
        return Bohren1987.albedo(c, Stephens1978.tau(c, path, radius))

    def average(path, factor):
        return (1 - w) * albedo(a * factor, path) + w * albedo(b * factor, path)

    path = brentq(lambda p: average(p, 1) - x["observed"], 0.01, 0.5)
    uniform = brentq(
        lambda p: albedo((1 - w) * a + w * b, p) - x["observed"], 0.01, 0.5
    )
    return {
        "path_kg_m2": path,
        "uniform_bias_fraction": uniform / path - 1,
        "albedo_gain": average(path, 2) - x["observed"],
    }


def _rainout(u):
    warm, cool = u(294, 302), u(274, 281)
    remaining, split = u(0.22, 0.45), u(0.55, 0.82)
    oxygen, hydrogen = u(-0.020, -0.008), u(-0.130, -0.065)

    def delta(d0, a, b, c):
        def exponent(t):
            return expm1((a / t + b) / t + c)

        change = exponent(warm) * log(split) + exponent(cool) * log(remaining / split)
        return d0 + (1 + d0) * expm1(change)

    observed = delta(oxygen, 1137, -0.4156, -0.0020667)
    final = delta(hydrogen, 24844, -76.248, 0.052612)
    return (
        (
            "A vapour reservoir undergoes two Rayleigh rainout stages, first warm_K "
            "then cool_K, with immediate removal of equilibrium liquid. In the "
            "trace-isotope limit, a stage retaining fraction f of its incoming "
            "vapour multiplies its isotope ratio by f^(α-1). For liquid/vapour "
            "fractionation at T in K, ln(α) = a/T² + b/T + c, with (a,b,c) "
            "= (1137,-0.4156,-0.0020667) for 18O and (24844,-76.248,0.052612) "
            "for 2H. Deltas are dimensionless, δ = R/Rstd - 1, with a fixed "
            "standard for each isotope. "
            "Given initial d18O and d2H, final vapour final_d18O and remaining vapour "
            "fraction remaining relative to initial water, infer after_warm (fraction "
            "of initial vapour left between stages). Report final vapour final_d2H "
            "and pooled_d2H for all removed rain. Verify isotope inventory closure."
        ),
        {
            "warm_K": warm,
            "cool_K": cool,
            "d18O": oxygen,
            "d2H": hydrogen,
            "final_d18O": observed,
            "remaining": remaining,
        },
        {
            "after_warm": split,
            "final_d2H": final,
            "pooled_d2H": (hydrogen - remaining * final) / (1 - remaining),
        },
    )


def _native_rainout(x, c):
    from PySDM.physics.isotope_equilibrium_fractionation_factors import Majoube1971
    from PySDM.physics.isotope_ratio_evolution import RayleighDistillation
    from scipy.optimize import brentq

    f = x["remaining"]

    def ratio(split, alpha):
        evolve = RayleighDistillation.R_over_R0
        return evolve(c, split, alpha(c, x["warm_K"])) * evolve(
            c, f / split, alpha(c, x["cool_K"])
        )

    target = (1 + x["final_d18O"]) / (1 + x["d18O"])
    split = brentq(lambda s: ratio(s, Majoube1971.alpha_l_18O) - target, f, 1)
    initial = 1 + x["d2H"]
    final = initial * ratio(split, Majoube1971.alpha_l_2H)
    pooled = (initial - f * final) / (1 - f)
    return {
        "after_warm": split,
        "final_d2H": final - 1,
        "pooled_d2H": pooled - 1,
    }


def _partition(u):
    base, top = u(274, 278), u(238, 242)
    low, high, depth = u(6e-5, 1.2e-4), u(2.2e-4, 3.5e-4), u(4800, 5900)
    exponent, probe = u(1.4, 3.2), u(254, 262)
    # Normalised height: all liquid up to z0, then a power law over width w.
    z0 = (base - 270) / (base - top)
    w = 25 / (base - top)
    slope = high - low
    warm = low * z0 + slope * z0**2 / 2
    mixed = w * (
        (low + slope * z0) / (exponent + 1)
        + w * slope / ((exponent + 1) * (exponent + 2))
    )
    liquid = depth * (warm + mixed)
    total = depth * (low + high) / 2
    return (
        (
            "Across a cloud of depth depth_m in metres, temperature varies linearly "
            "from base_K to top_K in K and total condensate mass density varies "
            "linearly from base_kg_m3 to top_kg_m3 in kg/m³. The liquid "
            "mass fraction is zero at and below 245 K, one at and above 270 K, "
            "and ((T-245)/25)^exponent in between (T in K). Fit the positive "
            "exponent from observed liquid fraction at probe_K. Integrate both "
            "phases over the entire column, reporting liquid_kg_m2 and ice_kg_m2 in kg/m². "
            "Report bulk_fraction (column liquid mass divided by total condensate "
            "mass). Check closure against the total path and explain why the "
            "mid-height fraction need not equal bulk_fraction."
        ),
        {
            "base_K": base,
            "top_K": top,
            "base_kg_m3": low,
            "top_kg_m3": high,
            "depth_m": depth,
            "probe_K": probe,
            "observed": ((probe - 245) / 25) ** exponent,
        },
        {
            "exponent": exponent,
            "liquid_kg_m2": liquid,
            "ice_kg_m2": total - liquid,
            "bulk_fraction": liquid / total,
        },
    )


def _native_partition(x, c):
    from PySDM.physics.bulk_phase_partitioning import KaulEtAl2015
    from scipy.integrate import quad
    from scipy.optimize import brentq

    def fraction(t, n):
        constants = c._replace(
            bulk_phase_partitioning_T_cold=245,
            bulk_phase_partitioning_T_warm=270,
            bulk_phase_partitioning_exponent=n,
        )
        return KaulEtAl2015.liquid_fraction(constants, t)

    n = brentq(lambda n: fraction(x["probe_K"], n) - x["observed"], 0.1, 5)
    lapse = (x["base_K"] - x["top_K"]) / x["depth_m"]

    def path(liquid):
        def density(z):
            f = fraction(x["base_K"] - lapse * z, n)
            total = (
                x["base_kg_m3"] + (x["top_kg_m3"] - x["base_kg_m3"]) * z / x["depth_m"]
            )
            return total * (f if liquid else 1 - f)

        limits = [(x["base_K"] - t) / lapse for t in (270, 245)]
        return quad(density, 0, x["depth_m"], points=limits)[0]

    liquid, ice = path(True), path(False)
    return {
        "exponent": n,
        "liquid_kg_m2": liquid,
        "ice_kg_m2": ice,
        "bulk_fraction": liquid / (liquid + ice),
    }


def _ascent(u):
    temp, p, rh = u(290, 301), u(86000, 101000), u(0.51, 0.84)
    k = _RD / 1005

    def log_sat(t):
        return log(611.2) + 17.67 * (t - 273.15) / (t - 29.65)

    log_e = log_sat(temp) + log(rh)
    lo, hi = temp - 25, temp
    for _ in range(60):
        t = (lo + hi) / 2
        if log_sat(t) > log_e + log(t / temp) / k:
            hi = t
        else:
            lo = t
    # Find saturation in temperature coordinates, then integrate hydrostatics.
    pressure = p * (t / temp) ** (1 / k)
    gas = 1 / ((1 - exp(log_e) / p) / _RD + exp(log_e) / p / _RV)
    height = (temp - t) * gas / (9.80665 * k)
    return (
        (
            "Start at z=0 m with T_K, pressure p_Pa and water RH (fraction). Ascend "
            "hydrostatically at constant vapour/dry-air mass mixing ratio and "
            "constant standard potential temperature T(100000 Pa/p)^(Rd/cpd). "
            "Use liquid saturation pressure es(T) = 611.2 exp(17.67 (T-273.15)/"
            "(T-29.65)) Pa for T in K. With vapour pressure e, RH=e/es, "
            "e/p is conserved until saturation and dp/dz = -g ρ with "
            "ρ = (p-e)/(Rd T) + e/(Rv T). Use "
            f"Rd={_RD}, Rv={_RV}, cpd=1005 in J/(kg K), g=9.80665 m/s². "
            "Locate first saturation. Report height_m, pressure_Pa and dry_bias_m "
            "(height using ρ = p/(Rd T) in hydrostatic balance minus true height, "
            "retaining the same vapour partial pressure relation to total pressure). "
            "Explain the bias sign and check RH at the crossing."
        ),
        {"T_K": temp, "p_Pa": p, "RH": rh},
        {
            "height_m": height,
            "pressure_Pa": pressure,
            "dry_bias_m": height * (_RD / gas - 1),
        },
    )


def _native_ascent(x, c):
    from PySDM.physics.hydrostatics import ConstantGVapourMixingRatioAndThetaStd as law
    from PySDM.physics.saturation_vapour_pressure import Bolton1980
    from scipy.optimize import brentq

    p0, t0 = x["p_Pa"], x["T_K"]
    theta = t0 * (c.p1000 / p0) ** c.Rd_over_c_pd
    e0 = x["RH"] * Bolton1980.pvs_water(c, t0)
    q = c.Rd / c.Rv * e0 / (p0 - e0)

    def pressure(z, dry):
        if dry:
            return p0 * (1 - c.g_std * z / (c.c_pd * t0)) ** (1 / c.Rd_over_c_pd)
        return law.p_of_z_assuming_const_th_and_initial_water_vapour_mixing_ratio(
            c, p0, theta, q, z
        )

    def saturation(dry):
        def residual(z):
            p = pressure(z, dry)
            t = theta * (p / c.p1000) ** c.Rd_over_c_pd
            return e0 * p / p0 - Bolton1980.pvs_water(c, t)

        return brentq(residual, 0, 2500)

    height = saturation(False)
    return {
        "height_m": height,
        "pressure_Pa": pressure(height, False),
        "dry_bias_m": saturation(True) - height,
    }


_PROBLEMS = [
    (_activation, _native_activation),
    (_growth, _native_growth),
    (_fallout, _native_fallout),
    (_collision, _native_collision),
    (_immersion, _native_immersion),
    (_homogeneous, _native_homogeneous),
    (_optics, _native_optics),
    (_rainout, _native_rainout),
    (_partition, _native_partition),
    (_ascent, _native_ascent),
]


def build(index: int, seed: int) -> tuple[str, dict, dict[str, float]]:
    """Construct a deterministic public problem without importing PySDM."""
    if not 0 <= index < len(_PROBLEMS):
        raise IndexError(index)
    return _PROBLEMS[index][0](Random(seed).uniform)


def native(index: int, inputs: dict) -> dict[str, float]:
    """Use uncompiled PySDM physics methods so their returns can be traced."""
    if not 0 <= index < len(_PROBLEMS):
        raise IndexError(index)
    from PySDM import Formulae

    result = _PROBLEMS[index][1](inputs, Formulae().constants)
    return {key: float(value) for key, value in result.items()}
