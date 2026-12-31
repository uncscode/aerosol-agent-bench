"""Use SciPy lognormal diameter distributions in SI units."""

import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from scipy.stats import lognorm

FIELDS = ("number_cm3", "surface_um2_cm3", "mass_ug_m3")
LABELS = ("Number (cm⁻³)", "Surface (µm²/cm³)", "Mass (µg/m³)")


def distribution(mode):
    n = mode["number_m3"] if "number_m3" in mode else mode["number_cm3"] * 1e6
    d = mode["dg_nm"] * 1e-9 if "dg_nm" in mode else mode["dg_um"] * 1e-6
    rho = (
        mode["density_kg_m3"]
        if "density_kg_m3" in mode
        else mode["density_g_cm3"] * 1e3
    )
    s = np.log(mode["gsd"])
    # Cover five log-space standard deviations beyond the number and mass peaks.
    grid = d * np.exp(np.linspace(-5 * s, 3 * s**2 + 5 * s, 600))
    factors = n * np.array([1e-6, np.pi * 1e6, rho * np.pi / 6 * 1e9])
    return lognorm(s, scale=d), factors, grid


def main():
    modes = [
        distribution(m) for m in json.loads(Path("case.json").read_text())["modes"]
    ]
    diameter = np.unique(np.concatenate([grid for _, _, grid in modes]))
    powers = diameter ** np.array([[0], [2], [3]])
    curves = np.zeros_like(powers)
    rows = []
    for dist, factors, _ in modes:
        rows.append(factors * [1, dist.moment(2), dist.moment(3)])
        per_decade = dist.pdf(diameter) * diameter * np.log(10)
        curves += factors[:, None] * powers * per_decade

    rows.append(np.sum(rows, axis=0))
    results = [dict(zip(FIELDS, row.tolist())) for row in rows]
    Path("results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )

    fig = Figure(figsize=(7, 7), layout="constrained")
    axes = fig.subplots(3, 1, sharex=True)
    for axis, curve, label in zip(axes, curves, LABELS):
        axis.semilogx(diameter * 1e9, curve)
        axis.set_ylabel(label + "\nper log₁₀ D")
        axis.set_ylim(bottom=0)
    axes[-1].set_xlabel("Dry diameter D (nm)")
    fig.savefig("figure.png", dpi=150)


if __name__ == "__main__":
    main()
