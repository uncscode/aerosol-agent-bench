"""Synthetic chamber dosed from a solved follow-up, with incomplete observations."""

from itertools import combinations
from math import exp, expm1, isfinite, log
from random import Random

NOISE = (0.015, 0.025, 0.04, 0.06, 0.09, 0.13, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0)

# Each fixed scale has the SI units of its field. This is a controlled dosing
# rule for a new chamber, not a claim of physical continuity between studies.
ANCHORS = {
    "01": ("cross_m3", 3e9),
    "02": ("coated_active", 0.5),
    "03": ("half_liquid_kg_kg", 2e-4),
    "04": ("coating_kg", 5e-19),
    "05": ("vented_m3", 3e8),
    "06": ("air_final", 0.6),
    "07": ("chamber_m3", 1.5e8),
    "08": ("restart_m", 1e-7),
    "09": ("bc_pass", 0.35),
    "10": ("exposure_m3_s", 1e11),
    "11": ("required_ss", 0.005),
    "12": ("final_mass", 0.25),
    "13": ("line_m3", 5e8),
    "14": ("salt_retained", 0.4),
    "15": ("pair_kg_m3", 6e-10),
    "16": ("stop_s", 200),
    "17": ("new_events_m3", 3e3),
    "18": ("added_kg", 5e-14),
    "19": ("crossing_bc_kg", 4e-19),
    "20": ("added_m3", 1.5e9),
    "21": ("best_m3_s", 4e5),
    "22": ("pair_frozen", 0.3),
    "23": ("retained", 0.6),
    "24": ("added_wet_m", 1e-7),
    "25": ("peak_m3", 1e8),
    "26": ("mass_deposited", 0.4),
    "27": ("segmented_number", 0.25),
    "28": ("peak_reading", 0.015),
    "29": ("selected_number", 0.7),
    "30": ("diverted_fraction", 0.25),
    "31": ("area_share", 0.5),
    "32": ("best_albedo", 0.6),
    "33": ("coated_fraction", 0.6),
    "34": ("residue_kg_m3", 6e-9),
    "35": ("burst_m3", 2.5e9),
    "36": ("volume_left", 0.4),
    "37": ("cool_return", 0.35),
    "38": ("newcomers_m3", 1e8),
    "39": ("coarse_m3", 3.5e7),
    "40": ("quantile90_m3", 5e8),
    "41": ("cold_kg_m3", 2e-9),
    "42": ("warmed_liquid", 0.3),
    "43": ("paired_m3", 3e7),
    "44": ("retained_mol_m2", 4e-5),
    "45": ("monitor_m3", 3e8),
    "46": ("new_survival", 0.3),
    "47": ("entrained", 0.25),
    "48": ("final_area_m_inv", 4e-5),
    "49": ("stripped_kg_m3", 6e-9),
    "50": ("replay_m3", 5e8),
}

# Bits in order of dilution, wall loss, coagulation and evaporation.
PAIRS = tuple(a + b for a, b in combinations((1, 2, 4, 8), 2))


def _advance(state, rates, dt, n0):
    """Exact constant-rate evolution. Coagulation always uses the original N0."""
    n, mass, tracer = state
    d, w, c, e = rates
    loss = d + w
    exposure = -expm1(-loss * dt) / loss if loss else dt
    return (
        n * exp(-loss * dt) / (1 + c * (n / n0) * exposure),
        mass * exp(-(loss + e) * dt),
        tracer * exp(-d * dt),
    )


def _experiment(key, seed):
    rng = Random(f"chamber-v1:latent:{key}:{seed}")
    code = rng.choice(PAIRS)
    rates = [
        exp(rng.uniform(log(0.00015), log(0.0012))) if bit & code else 0.0
        for bit in (1, 2, 4, 8)
    ]
    multipliers = [rng.uniform(0.1, 2.0) for _ in rates]
    return code, rates, multipliers


def extend(key, seed, answers, sigma):
    """Pair all noise levels on identical latent physics and standard errors."""
    if not isfinite(sigma) or sigma < 0:
        raise ValueError("Expected a finite nonnegative log standard deviation")
    anchor, scale = ANCHORS[key]
    value = abs(float(answers[anchor]))
    dose = 0.5 + value / (scale + value)
    n0 = dose * 1e9
    initial = (n0, dose * 1e-8, 1e-8)
    code, rates, multipliers = _experiment(key, seed)
    n300 = _advance(initial, rates, 300, n0)[0]
    m600 = _advance(initial, rates, 600, n0)[1]
    at_switch = _advance(initial, rates, 900, n0)
    n900, m900, t900 = at_switch
    control = _advance(at_switch, rates, 1800, n0)
    changed = [a * b for a, b in zip(rates, multipliers, strict=True)]
    treated = _advance(at_switch, changed, 1800, n0)

    # One instrument gain per chamber. The intervention branches from the
    # latent state, so neither the gain nor the readout errors alter forecasts.
    rng = Random(f"chamber-v1:sensor:{key}:{seed}")
    gain = rng.gauss(0, sigma / 2)
    observed = [
        x * exp(gain + rng.gauss(0, sigma)) for x in (n300, n900, m600, m900, t900)
    ]
    return {
        "anchor": anchor,
        "scale": scale,
        "sigma": sigma,
        "observed": observed,
        "multipliers": multipliers,
    }, {
        "pair_code": code,
        "control_n_m3": control[0],
        "control_mass_kg_m3": control[1],
        "treated_n_m3": treated[0],
        "treated_mass_kg_m3": treated[1],
    }
