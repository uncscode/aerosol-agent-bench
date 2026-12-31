"""Independent spherical chamber reference using adaptive Debye integration."""

from math import exp, expm1, pi, sqrt
from random import Random

from scipy.integrate import quad

# Noise in log number measurements. Larger values give less information.
LEVELS = {1: 0.005, 2: 0.025, 3: 0.06, 4: 0.12, 5: 0.22, 6: 0.40, 7: 0.7}
FLOWS = [0.6, 1.8, 4.2, 8.4, 15.0]
EDDY = [0.02, 0.10, 0.6, 3.0, 12.0]


def wall_rate(eddy, diffusion, settling, radius):
    speed = sqrt(eddy * diffusion)
    x = pi * settling / (2 * speed)
    debye = quad(lambda t: t / expm1(t) if t else 1, 0, x, epsabs=1e-12)[0] / x
    return (6 * speed * debye / pi + 0.75 * settling) / radius


def predict(study, flow, eddy):
    radius = study["radius_m"]
    exchange = flow / 60000 / (4 * pi * radius**3 / 3)
    walls = [wall_rate(eddy, d, v, radius) for d, v in study["transport"]]

    def state(dt, multiplier):
        return [
            n * exp(-(w + exchange * multiplier) * dt)
            for n, w in zip(study["initial_cm3"], walls, strict=True)
        ]

    duration = study["sample_s"]
    horizon = study["future_s"]
    switch = study["flow_factor"]
    observed = state(duration, 1)
    future = [
        n * exp(-(w + exchange * switch) * horizon)
        for n, w in zip(observed, walls, strict=True)
    ]
    return {
        "sample": observed,
        "forecast": state(duration + horizon, 1),
        "switch": future,
        "wall_s": walls,
        "exchange_s": exchange,
    }


def packet(seed, level):
    rng = Random(seed)
    sensor = Random(f"noise{seed}")
    inputs = {}
    truth = {}
    for i in range(6):
        key = f"{i + 1:02}"
        item = {
            "radius_m": rng.uniform(0.30, 0.48),
            "initial_cm3": [rng.randint(700, 3000), rng.randint(100, 900)],
            "transport": [
                [rng.uniform(1.5e-8, 4e-8), rng.uniform(1e-7, 4e-7)],
                [rng.uniform(2e-11, 8e-11), rng.uniform(6e-5, 1.8e-4)],
            ],
            "sample_s": rng.choice([480, 720, 960]),
            "future_s": rng.choice([1500, 2400, 3000]),
            "flow_factor": rng.choice([0.25, 0.4, 1.7, 2.5]),
        }
        f, e = rng.choice(FLOWS), rng.choice(EDDY)
        actual = predict(item, f, e)
        item["measured_cm3"] = [
            n * exp(sensor.gauss(0, LEVELS[level])) for n in actual["sample"]
        ]
        inputs[key] = item
        truth[key] = {**actual, "flow_l_min": f, "eddy_s": e}
    return {
        "studies": inputs,
        "flow_options_l_min": FLOWS,
        "eddy_options_s": EDDY,
        "log_sigma": LEVELS[level],
    }, truth
