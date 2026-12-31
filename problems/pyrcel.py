"""Public pyrcel v2 problems with scalar references and separate native replays."""

from math import exp, log, pi, sqrt
from random import Random
from statistics import NormalDist

TITLES = [
    "Fog from isobaric mixing",
    "Stable and unstable haze equilibria",
    "Selective removal of dry aerosol mass",
    "Curvature versus transport in drop growth",
    "Updraft balancing competing droplets",
    "Supersaturation during a vertical excursion",
    "Retrieving a CCN spectrum",
    "Kinetic lag across a droplet spectrum",
    "Competition for vapor in the Abdul-Razzak and Ghan model",
    "Conserving volume after size discretization",
]

KERNELS = [
    ["es"],
    ["Seq", "Seq_approx"],
    ["moment", "pdf", "cdf"],
    ["dv", "ka", "Seq", "rho_air"],
    ["parcel_ode_sys"],
    ["parcel_ode_sys"],
    ["lognormal_activation"],
    ["binned_activation"],
    ["arg2000"],
    ["pdf", "moment"],
]

# Constants and empirical fits follow the installed v2 model conventions.
_RD, _RV = 8.314 / 0.0289, 8.314 / 0.018
_CP, _L, _G, _RHO = 1004.0, 2.25e6, 9.81, 1000.0
_NORMAL = NormalDist()

# State the closures in the public questions. Radii are always used, including
# in the Kelvin length and the activation thresholds.
_SATURATION = "For T in K, es=611.2 exp(17.67 (T-273.15)/(T-29.65)) Pa."
_AIR = "Use Rd=8.314/0.0289 J/(kg K), Cp=1004 J/(kg K), L=2.25e6 J/kg and g=9.81 m/s²."
_RV_UNITS = "Rv=8.314/0.018 J/(kg K)."
_KELVIN = (
    "Use radii in m and T in K. The Kelvin length is A=2 sigma/(rho_w Rv T), "
    "with sigma=0.0761-0.000155(T-273.15) N/m, rho_w=1000 kg/m³ and "
    f"{_RV_UNITS}"
)
_EQUILIBRIUM = (
    "For dry radius d and wet radius r, full equilibrium fractional supersaturation "
    "is S_eq=exp(A/r) (r³-d³)/(r³-d³+kappa d³)-1."
)
_THRESHOLD = (
    "At dry radius d the approximate kappa-Köhler critical wet radius is "
    "r_c=sqrt(3 kappa d³/A) and critical fractional supersaturation is "
    "S_c=2A/(3 r_c). Equilibrium activation requires S>=S_c."
)
_TRANSPORT = (
    "For pressure P in Pa, continuum diffusivity D0=2.11e-5 (T/273)^1.94/"
    "(1.01325e-5 P) m²/s and conductivity K0=(4.39+0.071 T)/1000 W/(m K). "
    "The growth coefficient G in m²/s satisfies "
    "1/G=rho_w [Rv T/(es D) + L/(T K) (L/(Rv T)-1)]."
)
_GROWTH = (
    "Use dr/dt=G (S-S_eq)/r. At radius r, 1/D=1/D0+sqrt(2 pi/(Rv T))/(accom r) "
    "and 1/K=1/K0+sqrt(2 pi/(Rd T))/(0.96 rho_air Cp r)."
)
_SOURCE = "For vertical speed V, alpha=(g/T) [L/(Cp Rv T)-1/Rd]."
_MODES = (
    "Each dry number mode has total concentration N_m3 in m^-3 and "
    "ln(radius/median_m) normally distributed with mean zero "
    "and standard deviation ln(gsd). Median dry radii are in m."
)


def _root(f, lo, hi):
    """Bisect a sign change, allowing either orientation."""
    left = f(lo)
    if left * f(hi) > 0:
        raise ValueError("unbracketed root")
    for _ in range(64):
        mid = (lo + hi) / 2
        if left * f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _sat(t):
    c = t - 273.15
    return 611.2 * exp(17.67 * c / (c + 243.5))


def _kelvin(t):
    return 2 * (0.0761 - 0.000155 * (t - 273.15)) / (_RHO * _RV * t)


def _mixing(u):
    p, cold, warm = u(78000, 99000), u(274, 277), u(295, 300)
    rh, x = u(0.95, 0.99), u(0.35, 0.65)
    d = {"P_Pa": p, "cold_K": cold, "warm_K": warm, "RH": rh, "warm_fraction": x}
    prompt = (
        "Mix two initially liquid-free air streams at P_Pa, both at fractional RH "
        "over water. warm_fraction is by dry air mass. Use vapor pressure e=RH es "
        "and vapor mixing ratio w=0.622 e/(P-e) in kg/kg dry air. Conserve total "
        "water and Cp T+L w with Cp=1004 J/(kg K) and L=2.25e6 J/kg. Ignore "
        "condensate heat capacity and fallout. Find the unadjusted supersaturation "
        "S_mix (e/es-1), then allow saturated equilibrium with liquid. Return "
        "final_K and liquid_kg_kg (kg liquid per kg dry air). Quantify how much "
        "latent heating reduces condensation compared with adjustment at fixed "
        f"mixed temperature. {_SATURATION}"
    )
    t = cold + x * (warm - cold)
    wc, ww = (0.622 / (p / (rh * _sat(a)) - 1) for a in (cold, warm))
    w = wc + x * (ww - wc)

    def balance(liquid):
        return liquid + 0.622 / (p / _sat(t + _L * liquid / _CP) - 1) - w

    liquid = _root(balance, 0, w)
    return (
        prompt,
        d,
        {
            "S_mix": p * w / ((0.622 + w) * _sat(t)) - 1,
            "final_K": t + _L * liquid / _CP,
            "liquid_kg_kg": liquid,
        },
    )


def _native_mixing(d):
    from pyrcel import constants as c
    from pyrcel.thermo import es
    from scipy.optimize import brentq

    p, x = d["P_Pa"], d["warm_fraction"]

    def vapor(t, rh=1.0):
        e = rh * float(es(t - 273.15))
        return c.epsilon * e / (p - e)

    cold, warm = d["cold_K"], d["warm_K"]
    t = (1 - x) * cold + x * warm
    w = (1 - x) * vapor(cold, d["RH"]) + x * vapor(warm, d["RH"])
    final = brentq(lambda a: c.Cp * (a - t) + c.L * (vapor(a) - w), t, warm)
    return {
        "S_mix": (p * w / (c.epsilon + w)) / es(t - 273.15) - 1,
        "final_K": final,
        "liquid_kg_kg": w - vapor(final),
    }


def _barrier(u):
    t, rd, k = u(278, 298), u(18e-9, 35e-9), u(0.06, 0.17)
    a = _kelvin(t) / rd
    s = u(0.5, 0.8) * sqrt(4 * a**3 / (27 * k))
    d = {"T_K": t, "dry_m": rd, "kappa": k, "S": s}
    prompt = (
        "At fixed fractional supersaturation S, a spherical particle with dry "
        "radius dry_m has two equilibrium wet sizes. Use the full curve at "
        "T_K to find stable_m and unstable_m (wet radii). Assume growth has "
        "the sign of S minus equilibrium supersaturation. Find water_kg, the "
        "added water mass from stable size to the unstable threshold, assuming "
        "additive volumes. Return approx_bias for that mass using both roots "
        "of the dilute curve S_eq=A/r-kappa (d/r)³ (approximate/full minus one). "
        "Quantify S minus S_eq after increasing each full-curve equilibrium "
        f"radius by a factor of 1.01. {_KELVIN} {_EQUILIBRIUM}"
    )
    # Solve in x = dry/wet radius. The approximate turning point lies
    # inside the two roots of both curves for the selected subcritical S.
    mid = sqrt(a / (3 * k))

    def gap(x):
        return a * x - log(1 + k * x**3 / (1 - x**3)) - log(1 + s)

    def dilute(x):
        return a * x - k * x**3 - s

    def roots(f):
        return rd / _root(f, mid, 1 - 1e-12), rd / _root(f, 0, mid)

    small, large = roots(gap)
    low, high = roots(dilute)
    delta = large**3 - small**3
    return (
        prompt,
        d,
        {
            "stable_m": small,
            "unstable_m": large,
            "water_kg": 4 * pi / 3 * delta * _RHO,
            "approx_bias": (high**3 - low**3) / delta - 1,
        },
    )


def _native_barrier(d):
    from pyrcel.thermo import Seq, Seq_approx
    from scipy.optimize import brentq, minimize_scalar

    t, rd, k = d["T_K"], d["dry_m"], d["kappa"]

    def roots(curve):
        # Solve in wet/dry radius ratio so absolute tolerances resolve both roots.
        def residual(ratio):
            return float(curve(ratio * rd, rd, t, k)) - d["S"]

        lo, hi = 1.0, 2e-6 / rd
        peak = minimize_scalar(
            lambda x: -residual(x), bounds=(lo, hi), method="bounded"
        )
        return rd * brentq(residual, lo, peak.x), rd * brentq(residual, peak.x, hi)

    small, large = roots(Seq)
    low, high = roots(Seq_approx)
    delta = large**3 - small**3
    return {
        "stable_m": small,
        "unstable_m": large,
        "water_kg": 4 * pi / 3 * delta * _RHO,
        "approx_bias": (high**3 - low**3) / delta - 1,
    }


def _modes(u):
    return {
        "median_m": [u(25e-9, 45e-9), u(85e-9, 120e-9)],
        "gsd": [u(1.4, 1.65), u(1.45, 1.7)],
        "N_m3": [u(400e6, 800e6), u(75e6, 180e6)],
    }


def _native_modes(d):
    """Convert SI modes to the micrometers and cm^-3 used by the modal APIs."""
    return (
        [r * 1e6 for r in d["median_m"]],
        d["gsd"],
        [n * 1e-6 for n in d["N_m3"]],
    )


def _removal(u):
    d = _modes(u)
    d["mass_pass"] = u(0.35, 0.7)
    prompt = (
        "A sharp impactor passes only radii below a common cutoff. "
        f"{_MODES} Assume equal density spheres. Infer cutoff_m (radius) "
        "from the downstream/upstream mass ratio mass_pass. Return passed_m3 "
        "(downstream number concentration in m^-3) "
        "and effective_m, the downstream third/second radius moment ratio in m. "
        "Quantify the error of assuming number transmission equals mass_pass."
    )
    modes = list(zip(d["median_m"], d["gsd"], d["N_m3"]))

    def below(r, j):
        # Exponential tilting shifts the normal mean in log radius.
        return sum(
            n
            * mu**j
            * exp(0.5 * (j * log(g)) ** 2)
            * _NORMAL.cdf(log(r / mu) / log(g) - j * log(g))
            for mu, g, n in modes
        )

    target = d["mass_pass"] * below(float("inf"), 3)
    cut = _root(lambda r: below(r, 3) - target, 1e-9, 5e-6)
    return (
        prompt,
        d,
        {
            "cutoff_m": cut,
            "passed_m3": below(cut, 0),
            "effective_m": target / below(cut, 2),
        },
    )


def _native_removal(d):
    from pyrcel import MultiModeLognorm
    from scipy.integrate import quad
    from scipy.optimize import brentq

    mix = MultiModeLognorm(*_native_modes(d))
    target = d["mass_pass"] * sum(m.moment(3) for m in mix.lognorms)

    def integral(x, j):
        return quad(lambda r: r**j * mix.pdf(r), 0, x, epsabs=1e-12)[0]

    cut = brentq(lambda r: integral(r, 3) - target, 0, 5)
    return {
        "cutoff_m": cut * 1e-6,
        "passed_m3": mix.cdf(cut) * 1e6,
        "effective_m": target / integral(cut, 2) * 1e-6,
    }


def _diffusivity(t, p):
    # Preserve v2's empirical pressure scaling, including its numeric multiplier.
    return 2.11e-5 * (t / 273) ** 1.94 / (1.01325e-5 * p)


def _resistance(t, p, r, rho, accom):
    """Reciprocal growth coefficient, in s/m². Infinite r gives continuum."""
    inv_d = 1 / _diffusivity(t, p) + sqrt(2 * pi / (_RV * t)) / (accom * r)
    inv_k = 1000 / (4.39 + 0.071 * t) + sqrt(2 * pi / (_RD * t)) / (
        0.96 * rho * _CP * r
    )
    return _RHO * (_RV * t * inv_d / _sat(t) + _L / t * (_L / (_RV * t) - 1) * inv_k)


def _growth(u):
    t, p, s = u(280, 295), u(76000, 98000), u(0.005, 0.009)
    r0, end, ac = u(4e-7, 6e-7), u(2e-6, 3e-6), u(0.07, 0.4)
    rho = p / (_RD * t * (1 + 0.61 * 0.622 * (1 + s) * _sat(t) / p))
    d = {"T_K": t, "P_Pa": p, "S": s, "initial_m": r0, "final_m": end, "accom": ac}
    prompt = (
        "In a fixed reservoir at fractional supersaturation S, grow a pure "
        "water drop from initial_m to final_m (radii) with accommodation "
        "accom. Use S_eq=exp(A/r)-1 and fixed air density "
        "rho_air=P/[Rd T (1+0.61 q)] with q=0.622 (1+S) es/P. Return "
        "growth_s and two relative timing biases (modified/full minus one). "
        "For planar_bias set S_eq=0 only. For continuum_bias replace only "
        "D and K by D0 and K0. Quantify which simplification has the larger "
        f"effect. {_AIR} {_SATURATION} {_KELVIN} {_TRANSPORT} {_GROWTH}"
    )

    def elapsed(planar=False, continuum=False):
        h = (end - r0) / 256
        total = 0.0
        for i in range(257):
            r = r0 + i * h
            weight = 1 if i in (0, 256) else 2 + 2 * (i % 2)
            resistance = _resistance(t, p, float("inf") if continuum else r, rho, ac)
            drive = s if planar else 1 + s - exp(_kelvin(t) / r)
            total += weight * r * resistance / drive
        return h * total / 3

    time = elapsed()
    return (
        prompt,
        d,
        {
            "growth_s": time,
            "planar_bias": elapsed(planar=True) / time - 1,
            "continuum_bias": elapsed(continuum=True) / time - 1,
        },
    )


def _native_growth(d):
    import numpy as np
    from pyrcel import constants as c
    from pyrcel.thermo import Seq, dv, dv_cont, es, ka, ka_cont, rho_air

    t, p, s = d["T_K"], d["P_Pa"], d["S"]
    lo, hi = d["initial_m"], d["final_m"]
    nodes, weights = np.polynomial.legendre.leggauss(48)
    r = lo + (hi - lo) * (nodes + 1) / 2
    conductivity = ka(t, rho_air(t, p, 1 + s), r)
    diffusion = dv(t, r, p, d["accom"])
    eq = Seq(r, 0.0, t, 0.0)

    def elapsed(k, diff, equilibrium):
        thermal = c.L * c.rho_w * (c.L / (c.Rv * t) - 1) / (k * t)
        vapor = c.rho_w * c.Rv * t / (es(t - 273.15) * diff)
        return (
            (hi - lo) / 2 * np.dot(weights, r * (vapor + thermal) / (s - equilibrium))
        )

    time = elapsed(conductivity, diffusion, eq)
    return {
        "growth_s": time,
        "planar_bias": elapsed(conductivity, diffusion, 0) / time - 1,
        "continuum_bias": elapsed(ka_cont(t), dv_cont(t, p), eq) / time - 1,
    }


def _balance(u):
    t, p, s = u(280, 294), u(78000, 98000), u(0.0012, 0.002)
    dry = [u(25e-9, 35e-9), u(60e-9, 90e-9)]
    wet = [u(1.8e-7, 2.4e-7), u(4e-6, 6e-6)]
    counts, kappas = [u(120e6, 220e6), u(150e6, 250e6)], [u(0.1, 0.2), u(0.3, 0.6)]
    ac = u(0.25, 0.95)
    d = {
        "T_K": t,
        "P_Pa": p,
        "S": s,
        "dry_m": dry,
        "wet_m": wet,
        "N_m3": counts,
        "kappa": kappas,
        "accom": ac,
    }
    prompt = (
        "At this instant two bins share fractional supersaturation S. Given "
        "dry_m and wet_m radii, bin concentrations N_m3 in m^-3, "
        "condensation coefficient accom and no ice, find updraft_m_s giving "
        "zero instantaneous dS/dt. "
        "Return small_m_s (signed wet radius tendency of bin 0), net_kg_kg_s "
        "(net liquid tendency per kg dry air) and dT_K_s at that updraft. "
        "Quantify the vapor budget error if the evaporating bin is omitted. "
        f"{_AIR} {_SATURATION} {_KELVIN} {_EQUILIBRIUM} {_TRANSPORT} {_GROWTH} "
        "Set e=(1+S) es, wv=(Rd/Rv) e/(P-e) and rho_air=P/[Rd T (1+0.61 wv)]. "
        "Compute liquid tendency Q in kg/(kg dry air s) from spherical growth "
        "at fixed dry cores, using dry air density (P-e)/(Rd T). "
        f"{_SOURCE} Use dS/dt=alpha V-gamma Q, "
        "gamma=P Rv/(Rd es)+L²/(Cp Rv T²) and Cp dT/dt=L Q-g V."
    )
    e = (1 + s) * _sat(t)
    wv = (_RD / _RV) * e / (p - e)
    rho = p / (_RD * t * (1 + 0.61 * wv))
    rates = []
    flux = 0.0
    for a, r, n, k in zip(dry, wet, counts, kappas):
        v = (a / r) ** 3
        eq = exp(_kelvin(t) / r) * (1 - v) / (1 - v + k * v)
        rate = (1 + s - eq) / (r * _resistance(t, p, r, rho, ac))
        rates.append(rate)
        flux += 4 * pi * n * _RHO * r**2 * rate
    liquid = flux * _RD * t / (p - e)
    alpha = _G * (_L / (_CP * _RV * t) - 1 / _RD) / t
    gamma = p * _RV / (_RD * _sat(t)) + _L**2 / (_CP * _RV * t**2)
    speed = gamma * liquid / alpha
    return (
        prompt,
        d,
        {
            "updraft_m_s": speed,
            "small_m_s": rates[0],
            "net_kg_kg_s": liquid,
            "dT_K_s": (_L * liquid - _G * speed) / _CP,
        },
    )


def _native_balance(d):
    import jax.numpy as jnp
    from pyrcel import constants as c
    from pyrcel.parcel_aux import parcel_ode_sys
    from pyrcel.thermo import es

    t, p, s = d["T_K"], d["P_Pa"], d["S"]
    e = (1 + s) * es(t - 273.15)
    wv = c.Mw / c.Ma * e / (p - e)
    dry = jnp.array(d["dry_m"])
    wet = jnp.array(d["wet_m"])
    n = jnp.array(d["N_m3"])
    wc = 4 * pi / 3 * c.rho_w * jnp.sum(n * (wet**3 - dry**3)) * c.Rd * t / (p - e)
    y = jnp.array([0, p, t, wv, wc, 0, s, *wet])

    def rhs(v):
        return parcel_ode_sys(0, y, (dry, n, jnp.array(d["kappa"]), d["accom"], v))

    still = rhs(0)[6]
    speed = -still / (rhs(1)[6] - still)
    dy = rhs(speed)
    return {
        "updraft_m_s": speed,
        "small_m_s": dy[7],
        "net_kg_kg_s": dy[4],
        "dT_K_s": dy[2],
    }


def _excursion(u):
    t, p, s0 = u(282, 295), u(80000, 98000), -u(0.005, 0.009)
    v, duration = u(1.6, 2.4), u(95, 125)
    d = {"T_K": t, "P_Pa": p, "S_initial": s0, "start_m_s": v, "duration_s": duration}
    prompt = (
        "An aerosol-free adiabatic parcel starts at z=0 and fractional S_initial. "
        "Velocity decreases linearly from +start_m_s to -start_m_s over duration_s. "
        "There is no phase change. Evolve prognostic supersaturation even above "
        f"saturation. {_AIR} {_RV_UNITS} {_SOURCE} Use dz/dt=V, Cp dT/dt=-g V and "
        "dS/dt=alpha V at the evolving T. Return first saturation "
        "height onset_m, peak fractional S_max and total positive_S_s (seconds "
        "with S>0). Quantify the delay from launch to the first crossing."
    )

    # In the absence of condensation the Ghan source integrates in height.
    def saturation(z):
        temp = t - _G * z / _CP
        return s0 + _L / _RV * (1 / temp - 1 / t) + _CP / _RD * log(temp / t)

    top = v * duration / 4
    z = _root(saturation, 0, top)
    return (
        prompt,
        d,
        {
            "onset_m": z,
            "S_max": saturation(top),
            "positive_S_s": duration * sqrt(1 - z / top),
        },
    )


def _native_excursion(d):
    import jax.numpy as jnp
    from pyrcel import InterpolatedUpdraft
    from pyrcel import constants as c
    from pyrcel.parcel_aux import parcel_ode_sys
    from pyrcel.thermo import es
    from scipy.integrate import solve_ivp

    p, t, s = d["P_Pa"], d["T_K"], d["S_initial"]
    v, end = d["start_m_s"], d["duration_s"]
    e = (1 + s) * es(t - 273.15)
    initial = [0, p, t, c.Mw / c.Ma * e / (p - e), 0, 0, s]
    args = (jnp.empty(0),) * 3 + (1.0, InterpolatedUpdraft([0, end], [v, -v]))

    def rhs(time, y):
        return parcel_ode_sys(time, jnp.asarray(y), args)

    sol = solve_ivp(
        rhs,
        (0, end),
        initial,
        events=lambda time, y: y[6],
        t_eval=[end / 2],
        max_step=end / 6,
        first_step=end / 8,
        rtol=1e-9,
        atol=1e-12,
    )
    first, last = sol.t_events[0]
    return {
        "onset_m": sol.y_events[0][0, 0],
        "S_max": sol.y[6, 0],
        "positive_S_s": last - first,
    }


def _spectrum(u):
    t, mu, n = u(288, 297), u(42e-9, 63e-9), u(300e6, 900e6)
    sigma, k, cold = u(1.35, 1.7), u(0.2, 0.55), u(274, 282)
    median = sqrt(4 * (_kelvin(t) / mu) ** 3 / (27 * k))
    levels = [0.0015, 0.0035]

    def count(s, crit):
        return n * _NORMAL.cdf(log(s / crit) / (1.5 * log(sigma)))

    d = {
        "T_K": t,
        "median_m": mu,
        "N_m3": n,
        "S": levels,
        "active_m3": [count(s, median) for s in levels],
        "test_K": cold,
        "test_S": u(0.002, 0.003),
    }
    prompt = (
        "One internally mixed lognormal mode has known number median dry radius "
        "median_m in m and total number concentration N_m3 in m^-3. Two "
        "equilibrium CCN concentrations active_m3 in m^-3 at "
        "fractional supersaturations S were measured at T_K. The standard "
        "deviation of ln(dry radius/median_m) is ln(gsd). Recover gsd and kappa, "
        "both invariant with temperature. Return these and "
        "test_m3 in m^-3 at test_K and fractional test_S. Quantify the bias from "
        "holding the original critical supersaturation fixed during cooling. "
        f"{_KELVIN} {_THRESHOLD}"
    )
    shifted = median * (_kelvin(cold) / _kelvin(t)) ** 1.5
    return (
        prompt,
        d,
        {"gsd": sigma, "kappa": k, "test_m3": count(d["test_S"], shifted)},
    )


def _native_spectrum(d):
    import numpy as np
    from pyrcel.activation import lognormal_activation
    from scipy.optimize import least_squares

    mu, n = d["median_m"], d["N_m3"]

    def residual(x):
        pred, _ = lognormal_activation(np.array(d["S"]), mu, x[0], n, x[1], T=d["T_K"])
        return np.asarray(pred) - d["active_m3"]

    g, k = least_squares(residual, [1.5, 0.35], bounds=([1.05, 0.01], [3, 1])).x
    count, _ = lognormal_activation(d["test_S"], mu, g, n, k, T=d["test_K"])
    return {"gsd": g, "kappa": k, "test_m3": count}


def _lag(u):
    t, k = u(280, 295), u(0.27, 0.39)
    dry = [20e-9, 30e-9, 45e-9, 60e-9, 90e-9, 130e-9]
    wet = [
        6e-8,
        1e-7,
        u(1.8e-7, 2.15e-7),
        u(5.1e-7, 6.1e-7),
        u(6.5e-7, 1.05e-6),
        u(1.1e-6, 1.2e-6),
    ]
    counts = [u(20e6, 130e6) for _ in dry]
    s = u(0.0034, 0.006)
    d = {
        "T_K": t,
        "kappa": k,
        "dry_m": dry,
        "wet_m": wet,
        "N_m3": counts,
        "S_max": s,
    }
    prompt = (
        "For these sorted dry_m and corresponding wet_m radii, bin concentrations "
        "N_m3 in m^-3 and peak fractional supersaturation S=S_max at T_K, "
        "return number concentrations in m^-3. Use eq_m3 for equilibrium "
        "eligible bins, window_m3 for the kinetic window from the first "
        "eligible bin reaching critical wet size through all larger dry bins, "
        "and crossed_m3 counting only eligible bins individually at or above "
        "critical wet size. Quantify the window's overcount relative to direct "
        f"crossing. {_KELVIN} {_THRESHOLD}"
    )
    a = _kelvin(t)
    eq, window, crossed = 0.0, 0.0, 0.0
    for rd, rw, n in zip(dry, wet, counts):
        critical = sqrt(3 * k * rd**3 / a)
        if 2 * a / (3 * critical) <= s:
            eq += n
            if rw >= critical:
                crossed += n
        if crossed:
            window += n
    return prompt, d, {"eq_m3": eq, "window_m3": window, "crossed_m3": crossed}


def _native_lag(d):
    import numpy as np
    from pyrcel.activation import binned_activation

    n = np.array(d["N_m3"])
    eq, window, _, lag = binned_activation(
        d["S_max"],
        d["T_K"],
        np.array(d["wet_m"]),
        np.array(d["dry_m"]),
        n,
        d["kappa"],
    )
    total = n.sum()
    return {
        "eq_m3": total * eq,
        "window_m3": total * window,
        "crossed_m3": total * window * (1 - lag),
    }


def _competition(u):
    d = _modes(u)
    t, p, v = u(278, 295), u(80000, 98000), u(0.5, 1.6)
    d.update(T_K=t, P_Pa=p, speed_m_s=v, kappa=[u(0.22, 0.4), u(0.45, 0.7)])
    prompt = (
        "Use the Abdul-Razzak and Ghan (2000) parameterization below at "
        f"V=speed_m_s with mode-specific kappa. {_MODES} Start "
        "with mode 0 alone, then add mode 1 at unchanged forcing. Report "
        "S_ratio (joint/initial peak fractional supersaturation), displaced_m3 "
        "(loss of activated mode 0) and gain_m3 (net change in total activated "
        "number, joint minus initial), both in m^-3. Quantify the error of "
        "adding the joint mode 1 count without accounting for competition. "
        f"{_AIR} {_SATURATION} {_KELVIN} {_THRESHOLD} {_TRANSPORT} "
        f"Use D=D0 and K=K0. {_SOURCE} Set b=sqrt(alpha V/G), zeta=2 A b/3 "
        "and gamma=Rv T/es+(Rd/Rv) L²/(Cp T P). For each mode let N be "
        "its total number per m³, s its S_c at the median dry radius, "
        "h=ln(gsd) and eta=b³/(2 pi rho_w gamma N). Each mode contributes "
        "[0.5 exp(2.5 h²) (zeta/eta)^1.5 + (1+0.25 h) (s²/(eta+3 zeta))^0.75]/s² "
        "to 1/S². Sum over present modes to obtain 1/S². Apply this common peak "
        "to each continuous dry spectrum."
    )
    alpha_v = v * _G / t * (_L / (_CP * _RV * t) - 1 / _RD)
    gamma = _RV * t / _sat(t) + _RD / _RV * _L**2 / (_CP * t * p)
    scale = sqrt(alpha_v * _resistance(t, p, float("inf"), 1, 1))
    zeta = 2 * _kelvin(t) * scale / 3
    weights, thresholds = [], []
    for mu, g, n, k in zip(d["median_m"], d["gsd"], d["N_m3"], d["kappa"]):
        sc = sqrt(4 * (_kelvin(t) / mu) ** 3 / (27 * k))
        thresholds.append(sc)
        eta = scale**3 / (2 * pi * _RHO * gamma * n)
        # Contributions to inverse peak supersaturation squared.
        weights.append(
            0.5 * exp(2.5 * log(g) ** 2) * (zeta / eta) ** 1.5 / sc**2
            + (1 + 0.25 * log(g)) / (sqrt(sc) * (eta + 3 * zeta) ** 0.75)
        )

    def activated(i, weight):
        z = -log(weight * thresholds[i] ** 2) / (3 * log(d["gsd"][i]))
        return d["N_m3"][i] * _NORMAL.cdf(z)

    total = sum(weights)
    lost = activated(0, weights[0]) - activated(0, total)
    return (
        prompt,
        d,
        {
            "S_ratio": sqrt(weights[0] / total),
            "displaced_m3": lost,
            "gain_m3": activated(1, total) - lost,
        },
    )


def _native_competition(d):
    from pyrcel.activation import arg2000

    medians, gsds, counts = _native_modes(d)

    def run(n):
        return arg2000(
            d["speed_m_s"],
            d["T_K"],
            d["P_Pa"],
            medians[:n],
            gsds[:n],
            counts[:n],
            d["kappa"][:n],
        )

    original, before, _ = run(1)
    joint, after, _ = run(2)
    return {
        "S_ratio": joint / original,
        "displaced_m3": (before[0] - after[0]) * 1e6,
        "gain_m3": (after.sum() - before[0]) * 1e6,
    }


def _discretization(u):
    d = _modes(u)
    lo, hi = u(8e-9, 14e-9), u(2.1e-7, 2.8e-7)
    bins = int(u(7, 12))
    d.update(lower_m=lo, upper_m=hi, bins=bins)
    prompt = (
        f"Discretize a mixture of two modes. {_MODES} Divide lower_m to "
        "upper_m into 'bins' equal log intervals. For each interval apply "
        "one trapezoid to dN/dr in linear radius for the count and use the "
        "geometric mean of its edges as representative radius. Treat full "
        "untruncated lognormal moments as truth. First rescale all bin counts "
        "uniformly to conserve number, then multiply all representative radii "
        "by a common factor to conserve spherical volume too. Return count_factor, "
        "radius_factor and area_bias (corrected/full surface area minus one). "
        "Quantify whether conserving both moments also restores area."
    )
    modes = list(zip(d["median_m"], d["gsd"], d["N_m3"]))

    def exact(j):
        return sum(n * mu**j * exp(0.5 * j**2 * log(g) ** 2) for mu, g, n in modes)

    def density(r):
        return sum(
            n * _NORMAL.pdf(log(r / mu) / log(g)) / (r * log(g)) for mu, g, n in modes
        )

    ratio = (hi / lo) ** (1 / bins)
    moments = [0.0] * 4
    for i in range(bins):
        left = lo * ratio**i
        count = left * (ratio - 1) * (density(left) + density(left * ratio)) / 2
        for j in (0, 2, 3):
            moments[j] += count * (left * sqrt(ratio)) ** j
    f = exact(0) / moments[0]
    h = (exact(3) / (f * moments[3])) ** (1 / 3)
    return (
        prompt,
        d,
        {
            "count_factor": f,
            "radius_factor": h,
            "area_bias": f * h**2 * moments[2] / exact(2) - 1,
        },
    )


def _native_discretization(d):
    from pyrcel import AerosolSpecies, MultiModeLognorm

    mix = MultiModeLognorm(*_native_modes(d))
    pop = AerosolSpecies(
        "mixture",
        mix,
        0.3,
        bins=d["bins"],
        r_min=d["lower_m"] * 1e6,
        r_max=d["upper_m"] * 1e6,
    )

    def target(j):
        return sum(m.moment(j) for m in mix.lognorms)

    f = target(0) / pop.total_N
    n, r = f * pop.Nis * 1e-6, pop.r_drys * 1e6
    h = (target(3) / (n @ r**3)) ** (1 / 3)
    return {
        "count_factor": f,
        "radius_factor": h,
        "area_bias": (n @ (r * h) ** 2) / target(2) - 1,
    }


_CASES = [
    (_mixing, _native_mixing),
    (_barrier, _native_barrier),
    (_removal, _native_removal),
    (_growth, _native_growth),
    (_balance, _native_balance),
    (_excursion, _native_excursion),
    (_spectrum, _native_spectrum),
    (_lag, _native_lag),
    (_competition, _native_competition),
    (_discretization, _native_discretization),
]


def build(index: int, seed: int) -> tuple[str, dict, dict[str, float]]:
    """Generate a reproducible public instance without importing pyrcel."""
    if not 0 <= index < len(_CASES):
        raise IndexError(index)
    return _CASES[index][0](Random(seed).uniform)


def native(index: int, inputs: dict) -> dict[str, float]:
    """Run the public native smoke using only the supplied observations."""
    if not 0 <= index < len(_CASES):
        raise IndexError(index)
    return {k: float(v) for k, v in _CASES[index][1](inputs).items()}
