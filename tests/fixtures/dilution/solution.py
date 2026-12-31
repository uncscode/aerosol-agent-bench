"""Run a well-mixed chamber flush with Particula's CPU dilution process."""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import particula as par
from matplotlib.figure import Figure


def snapshot(aerosol, time_min):
    return {
        "time_min": time_min,
        "number_cm3": aerosol.particles.number_density.item() / 1e6,
        "tracer_ug_m3": aerosol.gas.concentration.item() * 1e9,
        "mass_kg": aerosol.particles.masses.item(),
    }


def simulate(case):
    sample_m3 = case["sample_l"] * 1e-3
    chamber_m3 = case["chamber_l"] * 1e-3
    aerosol = par.Aerosol(
        particles=par.particles.create_resolved_particle_data(
            masses=[case["mass_kg"]],
            density=1000.0,
            population=[case["number_cm3"] * 1e6 * sample_m3],
            volume=sample_m3,
        ),
        gas=par.gas.GasData(
            name=["tracer"],
            molar_mass=np.array([0.04]),
            concentration=np.array([[case["tracer_ug_m3"] * 1e-9]]),
            partitioning=np.array([False]),
        ),
        environment=par.gas.EnvironmentData(
            temperature=[298.15], pressure=[101325.0], saturation_ratio=[[0.0]]
        ),
    )

    times = case["times_min"]
    rows = [snapshot(aerosol, times[0])]
    for (start, end), flow in zip(pairwise(times), case["flows_l_min"], strict=True):
        flow_m3_s = flow * 1e-3 / 60
        strategy = par.dynamics.DilutionStrategy(coefficient=flow_m3_s / chamber_m3)
        par.dynamics.Dilution(strategy).execute(aerosol, time_step=(end - start) * 60)
        rows.append(snapshot(aerosol, end))
    return rows


def main():
    rows = simulate(json.loads(Path("case.json").read_text()))
    Path("results.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")

    times = [row["time_min"] for row in rows]
    fig = Figure(figsize=(7, 5), layout="constrained")
    number, tracer = fig.subplots(2, 1, sharex=True)
    number.plot(times, [row["number_cm3"] for row in rows], "o-", color="#1964a5")
    number.set_ylabel("Particle number (cm⁻³)")
    tracer.plot(times, [row["tracer_ug_m3"] for row in rows], "s-", color="#a8490a")
    tracer.set_ylabel("Inert tracer (µg m⁻³)")
    tracer.set_xlabel("Time (min)")
    for axis in (number, tracer):
        axis.set_ylim(bottom=0)
        axis.grid(alpha=0.25)
    fig.savefig("figure.png", dpi=150)


if __name__ == "__main__":
    main()
