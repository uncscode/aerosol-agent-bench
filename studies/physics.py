"""Synthetic well-mixed chambers with exact piecewise-constant propagation."""

from math import exp, expm1, sqrt
from random import Random

NAMES = ("exchange", "deposition", "coagulation", "formation", "uptake")
LIMITS = (
    (1e-4, 1 / 1500),  # exchange, s⁻¹
    (1e-4, 1 / 1500),  # deposition, s⁻¹
    (2e-13 / 3, 5e-13),  # coagulation, m³ s⁻¹
    (4e5 / 3, 3.5e6 / 3),  # formation, m⁻³ s⁻¹
    (2.5e-12 / 3, 7.5e-12),  # uptake, kg m⁻³ s⁻¹
)
PARTICLE_MASS_KG = 2e-19
# Preserve sensor resolution of 0.1 m⁻³ and 1e-16 kg m⁻³.
DECIMALS = {"N": 1, "M": 16, "T": 16}
# Number of observation times, log standard deviation, observed channels.
LEVELS = {
    1: (12, 0.001, "NMT"),
    2: (9, 0.01, "NMT"),
    3: (6, 0.035, "NMT"),
    4: (4, 0.08, "NMT"),
    5: (3, 0.12, "NM"),
    6: (2, 0.18, "NM"),
    6.5: (1, 0.21, "NM"),
    7: (1, 0.25, "N"),
}


def advance(state, rates, controls, dt):
    """Propagate [N (m⁻³), M (kg m⁻³), T (kg m⁻³)] for dt seconds."""
    d, w, k, j, g = (r * c for r, c in zip(rates, controls, strict=True))
    n, m, tracer = state
    loss = d + w
    # Shift Riccati equation to the stable equilibrium, then separate variables.
    decay = sqrt(loss**2 + 4 * k * j)
    if decay == 0:
        number = n / (1 + k * n * dt) + j * dt  # k*j == 0
    else:
        equilibrium = 2 * j / (loss + decay)
        delta = n - equilibrium
        number = equilibrium + delta * exp(-decay * dt) / (
            1 - k * delta * expm1(-decay * dt) / decay
        )
    exposure = -expm1(-loss * dt) / loss if loss else dt
    mass = m * exp(-loss * dt) + (g + PARTICLE_MASS_KG * j) * exposure
    return number, mass, tracer * exp(-d * dt)


def packet(seed, level):
    """Generate six unrelated runs. Changing the instrument leaves truth fixed."""
    rng = Random(seed)
    noise = Random(f"sensor-{seed}")
    count, sigma, channels = LEVELS[level]
    sample_times = {2160 * q // count for q in range(1, count + 1)}
    inputs, truth = {}, {}
    for i in range(6):
        key = f"{i + 1:02}"
        active = rng.sample(range(5), rng.randint(1, 4))
        rates = [
            rng.uniform(*bounds) if j in active else 0
            for j, bounds in enumerate(LIMITS)
        ]
        initial = [
            rng.randint(800, 4500) * 1_000_000,
            rng.randint(5, 25) / 1e9,
            rng.randint(10, 60) / 1e9,
        ]
        controls = [[rng.choice([0.3, 0.6, 1.0, 1.6]) for _ in NAMES] for _ in range(3)]
        state = initial
        readings = []
        for t in range(60, 2161, 60):
            state = advance(state, rates, controls[(t - 1) // 720], 60)
            if t in sample_times:
                readings.append(
                    {
                        "time_s": t,
                        **{
                            name: round(
                                value * exp(noise.gauss(0, sigma)), DECIMALS[name]
                            )
                            for name, value in zip(channels, state)
                        },
                    }
                )
        # Compare a changed operating point to continuation of the last settings.
        alt = [rng.choice([0, 2.5]) for _ in NAMES]
        inputs[key] = {
            "initial": initial,
            "controls": controls,
            "measurements": readings,
            "switch": alt,
        }
        truth[key] = {
            "active": [NAMES[j] for j in sorted(active)],
            "forecast": advance(state, rates, controls[-1], 1440)[:2],
            "intervention": advance(state, rates, alt, 1440)[:2],
        }
    return {"log_sigma": sigma, "studies": inputs}, truth
