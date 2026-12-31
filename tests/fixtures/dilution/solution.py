"""Run a well-mixed chamber flush with Particula's CPU dilution process."""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import particula as par
from matplotlib.figure import Figure


def snapshot(aerosol, time_s):
    return {
        "time_s": time_s,
        "number_m3": aerosol.particles.number_density.item(),
        "tracer_kg_m3": aerosol.gas.concentration.item(),
        "mass_kg": aerosol.particles.masses.item(),
    }


def simulate(case):
    sample_m3 = case["sample_m3"]
    aerosol = par.Aerosol(
        particles=par.particles.create_resolved_particle_data(
            masses=[case["mass_kg"]],
            density=1000.0,
            population=[case["number_m3"] * sample_m3],
            volume=sample_m3,
        ),
        gas=par.gas.GasData(
            name=["tracer"],
            molar_mass=np.array([0.04]),
            concentration=np.array([[case["tracer_kg_m3"]]]),
            partitioning=np.array([False]),
        ),
        environment=par.gas.EnvironmentData(
            temperature=[298.15], pressure=[101325.0], saturation_ratio=[[0.0]]
        ),
    )

    times = case["times_s"]
    rows = [snapshot(aerosol, times[0])]
    for (start, end), flow in zip(pairwise(times), case["flows_m3_s"], strict=True):
        strategy = par.dynamics.DilutionStrategy(coefficient=flow / case["chamber_m3"])
        par.dynamics.Dilution(strategy).execute(aerosol, time_step=end - start)
        rows.append(snapshot(aerosol, end))
    return rows


def main():
    rows = simulate(json.loads(Path("case.json").read_text()))
    Path("results.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")

    times = [row["time_s"] for row in rows]
    fig = Figure(figsize=(7, 5), layout="constrained")
    number, tracer = fig.subplots(2, 1, sharex=True)
    number.plot(times, [row["number_m3"] for row in rows], "o-", color="#1964a5")
    number.set_ylabel("Particle number (m⁻³)")
    tracer.plot(times, [row["tracer_kg_m3"] for row in rows], "s-", color="#a8490a")
    tracer.set_ylabel("Inert tracer (kg m⁻³)")
    tracer.set_xlabel("Time (s)")
    for axis in (number, tracer):
        axis.set_ylim(bottom=0)
        axis.grid(alpha=0.25)
    fig.savefig("figure.png", dpi=150)


if __name__ == "__main__":
    main()
