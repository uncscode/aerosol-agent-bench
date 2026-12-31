"""Package-neutral problems with explicit governing assumptions and units."""

from math import exp, expm1, log, pi
from random import Random
from statistics import NormalDist

TITLES = [
    "Separate ventilation from binary collisions",
    "Coupled zones after a ventilation change",
    "Truncated lognormal mass and optical area",
    "Finite vapour supply and a seed intervention",
    "Recover a source pulse from two delayed sensors",
    "Distinguish residence-time distributions",
    "Infer number and removal from censored optics",
    "Partition an uncertain loss between two mechanisms",
    "Size-selective sampling with channel cross-talk",
    "Bound survival under unknown process order",
]
KERNELS = [[] for _ in TITLES]


def build(index, seed):
    rng = Random(seed)
    u = rng.uniform
    t = u(120, 500)
    n = u(9e8, 2.4e9)
    if index == 0:
        a = u(0.0003, 0.002)
        b = u(2e-13, 2e-12)

        def evolve(x, rate):
            return x * exp(-rate * t) / (1 + b * x * (-expm1(-rate * t)) / rate)

        inputs = {
            "seconds": t,
            "initial_m3": n,
            "first_m3": evolve(n, a),
            "second_m3": evolve(evolve(n, a), a),
        }
        prompt = """A clean inlet and binary collisions give dN/dt = −aN − bN² in m⁻³ and seconds.
Recover both constants from successive exact observations one interval apart.
Then double ventilation a only and advance one more interval from the second observation.
Explain why a single decline cannot identify both terms and derive a limiting check."""
        expected = {
            "a_s_inv": a,
            "b_m3_s": b,
            "third_m3": evolve(inputs["second_m3"], 2 * a),
        }
    elif index == 1:
        from scipy.linalg import expm

        k = u(0.001, 0.003)
        a = u(0.0005, 0.002)
        inputs = {
            "initial_m3": [n, 0],
            "exchange_s_inv": k,
            "clean_s_inv": a,
            "interval_s": t,
        }
        prompt = """Two equal volumes exchange particles at k per second in each direction. For one
interval only zone 1 has additional clean ventilation at a per second. Then move this
ventilation to zone 2 for an equal interval. Find the final numbers per m³ in zones
1 and 2 and the fraction of original total removed. Quantify the error from treating
the zones as one perfectly mixed volume."""
        v = inputs["initial_m3"]
        for x, y in [(a, 0), (0, a)]:
            v = expm([[-t * (k + x), t * k], [t * k, -t * (k + y)]]) @ v
        expected = {
            "zone1_m3": float(v[0]),
            "zone2_m3": float(v[1]),
            "lost_fraction": float(1 - sum(v) / n),
        }
    elif index == 2:
        median = u(7e-8, 1.4e-7)
        s = u(0.3, 0.65)
        lo, hi = 5e-8, 2.3e-7
        inputs = {
            "number_m3": n,
            "median_m": median,
            "geometric_sd": exp(s),
            "pass_m": [lo, hi],
            "density_kg_m3": 1400,
        }

        def moment(p):
            def cdf(d):
                return NormalDist().cdf((log(d / median) - p * s * s) / s)

            return n * median**p * exp(0.5 * p * p * s * s) * (cdf(hi) - cdf(lo))

        prompt = """A sharp bandpass collects only spheres with diameters in pass_m from a lognormal
number distribution. Compute collected mass per ambient m³ in kg, projected area per
ambient m³ in m², and the collected number fraction. Demonstrate why scaling total
mass by the number fraction is biased."""
        expected = {
            "mass_kg_m3": pi / 6 * 1400 * moment(3),
            "area_m2_m3": pi / 4 * moment(2),
            "number_fraction": moment(0) / n,
        }
    elif index == 3:
        d = u(5e-8, 1e-7)
        c = u(2e-9, 9e-9)
        inputs = {
            "dry_m": d,
            "number_m3": n,
            "excess_kg_m3": c,
            "liquid_density_kg_m3": 1100,
            "uptake_m3_s": 1.2e-12,
            "time_s": t,
        }
        prompt = """Vapour excess E decays as dE/dt = −uptake × N × E. All lost excess forms a
uniform liquid shell on identical spheres. Compute excess remaining and outer
diameter at time_s. Repeat the outer diameter with double the original number
concentration and the same initial excess. Check shell mass closure and explain
the competition between sink strength and mass per seed."""

        def diameter(x):
            return (d**3 + 6 * c * (-expm1(-1.2e-12 * x * t)) / (pi * 1100 * x)) ** (
                1 / 3
            )

        expected = {
            "remaining_kg_m3": c * exp(-1.2e-12 * n * t),
            "outer_m": diameter(n),
            "double_m": diameter(2 * n),
        }
    elif index == 4:
        age = u(15, 50)
        amplitude = u(5e7, 3e8)
        tau = [25, 95]
        response = [amplitude * (1 - exp(-age / x)) for x in tau]
        inputs = {
            "sensor_tau_s": tau,
            "readings_m3": response,
            "shutoff_delay_s": t / 4,
        }
        prompt = """A step from zero to an unknown constant aerosol level occurred an unknown
time ago. Two initially zero sensors obey dy/dt=(level−y)/tau. The readings
are simultaneous. Infer age and level. The source goes to zero now. Predict
the slower sensor after shutoff_delay_s. Explain conditioning at long ages."""
        expected = {
            "age_s": age,
            "level_m3": amplitude,
            "slow_m3": response[1] * exp(-t / 4 / tau[1]),
        }
    elif index == 5:
        loss = u(0.001, 0.005)
        m = rng.randint(2, 7)
        inputs = {
            "mean_s": t,
            "loss_s_inv": loss,
            "outlet_fraction": (1 + loss * t / m) ** (-m),
        }
        prompt = """An aerosol undergoes first-order loss in a train of 1–12 equal, ideal,
well-mixed tanks in series at steady state. Infer the integer count from
the mean total residence time and exact outlet survival. Recompute survival
at half flow and compare it with plug flow at half flow. Explain the sign
of the discrepancy using residence-time variability."""
        expected = {
            "tanks": m,
            "half_survival": (1 + 2 * loss * t / m) ** (-m),
            "half_plug": exp(-2 * loss * t),
        }
    elif index == 6:
        a = u(0.002, 0.0035)
        cap = n * exp(-0.5 * a * t)
        inputs = {
            "spacing_s": t,
            "ceiling_m3": cap,
            "reported_m3": [cap, n * exp(-a * t), n * exp(-2 * a * t)],
        }
        prompt = """A counter clips at its ceiling. Exact uncensored concentration follows
N=N₀ exp(−kt) and readings start at time zero. Infer the initial number,
loss coefficient and time at which the counter left saturation. Quantify
the bias in k from treating the first reading as exact and using endpoints."""
        expected = {
            "initial_m3": n,
            "rate_s_inv": a,
            "release_s": log(n / cap) / a,
            "naive_rate_s_inv": 0.75 * a,
        }
    elif index == 7:
        rates = [u(0.001, 0.002), u(0.003, 0.006)]
        obs = n * exp(-u(*rates) * t)
        sd = 0.25
        inputs = {
            "initial_m3": n,
            "prior_A": 0.4,
            "observed_m3": obs,
            "rates_s_inv": rates,
            "seconds": t,
            "log_sd": sd,
        }
        prompt = """Exclusive mechanisms A and B give a constant exponential loss with the
listed respective rates. Measurement error on log number is zero-mean Gaussian.
Find posterior probability of A and the posterior mean noiseless concentration
at twice the observation time. A control halves B's rate only after observation.
Predict its posterior mean at that same horizon. Explain why extrapolating the
measured value as an exact state is inappropriate."""
        la, lb = [exp(-0.5 * ((log(obs / n) + r * t) / sd) ** 2) for r in rates]
        p = 0.4 * la / (0.4 * la + 0.6 * lb)

        def forecast(f):
            return n * (
                p * exp(-2 * rates[0] * t) + (1 - p) * exp(-(1 + f) * rates[1] * t)
            )

        expected = {
            "posterior_A": p,
            "baseline_m3": forecast(1),
            "control_m3": forecast(0.5),
        }
    elif index == 8:
        small = n
        large = u(1.2e8, 3.5e8)
        inputs = {
            "efficiencies": [0.65, 0.93],
            "response": [[0.9, 0.17], [0.1, 0.83]],
            "measured_m3": [
                0.9 * 0.65 * small + 0.17 * 0.93 * large,
                0.1 * 0.65 * small + 0.83 * 0.93 * large,
            ],
            "diameters_m": [65e-9, 200e-9],
        }
        prompt = """Sampling efficiencies first thin the two size bins. The response matrix
then maps sampled columns to measured rows. Invert both effects, then find the
large-bin fraction of total particle volume before sampling. Check by forward
projection and quantify the effect of reversing the correction order."""
        expected = {
            "small_m3": small,
            "large_m3": large,
            "large_volume_fraction": large * 200**3 / (small * 65**3 + large * 200**3),
        }
    elif index == 9:
        b = u(4e-13, 2e-12)
        f = u(0.3, 0.8)
        inputs = {
            "initial_m3": n,
            "duration_s": t,
            "quadratic_m3_s": b,
            "pulse_survival": f,
        }
        prompt = """Throughout the duration dN/dt=−bN². A single instantaneous dilution
pulse multiplies N by pulse_survival at an unknown instant in the closed time
interval. Compute tight lower and upper bounds on terminal number and the
expected terminal number for a uniformly distributed pulse time. Prove which
ordering yields the two extremes and check the limit of no dilution."""
        start = 1 + b * n * f * t
        end = 1 + b * n * t
        expected = {
            "lower_m3": f * n / end,
            "upper_m3": f * n / start,
            "mean_m3": f * n * log(end / start) / (end - start),
        }
    else:
        raise IndexError(index)
    return prompt, inputs, expected
