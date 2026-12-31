"""Matched equilibrium activation, independent stationary point reference."""

from math import expm1, log1p
from random import Random

from scipy.optimize import brentq

CONSTANTS = {
    "temperature_K": 293.17673612638225,
    "sigma_N_m": 0.073,
    "density_kg_m3": 1000.0,
    "gas_constant": 8.314472,
    "water_kg_mol": 0.018,
}
A = (
    4
    * CONSTANTS["sigma_N_m"]
    * CONSTANTS["water_kg_mol"]
    / (
        CONSTANTS["gas_constant"]
        * CONSTANTS["temperature_K"]
        * CONSTANTS["density_kg_m3"]
    )
)


def critical(dry_nm, kappa):
    """Solve d log S / d(wet/dry) = 0 for the supplied positive κ range."""
    ratio = A / (dry_nm * 1e-9)

    def residual(x):
        volume = x**3 - 1
        return 3 * kappa * x**4 - ratio * volume * (volume + kappa)

    x = brentq(residual, 1.0, 1e4)
    return (dry_nm * x, 100 * expm1(ratio / x - log1p(kappa / (x**3 - 1))))


def packet(seed):
    rng = Random(seed)
    data = {}
    truth = {}
    for i in range(6):
        bins = [
            {
                "dry_nm": rng.randint(lo, hi),
                "kappa": rng.choice([0.035, 0.08, 0.15, 0.3, 0.55, 0.85]),
                "number_cm3": rng.randint(50, 1800),
            }
            for lo, hi in [(25, 55), (60, 120), (125, 220)]
        ]
        wet, crit = map(
            list, zip(*(critical(b["dry_nm"], b["kappa"]) for b in bins), strict=True)
        )
        low, mid, high = sorted(crit)
        targets = [(low * mid) ** 0.5, (mid * high) ** 0.5]
        counts = [
            sum(b["number_cm3"] for c, b in zip(crit, bins, strict=True) if c <= s)
            for s in targets
        ]
        key = f"{i + 1:02}"
        data[key] = {"bins": bins, "ambient_pct": targets}
        truth[key] = {"wet_nm": wet, "critical_pct": crit, "eligible_cm3": counts}
    return {"constants": CONSTANTS, "studies": data}, truth
