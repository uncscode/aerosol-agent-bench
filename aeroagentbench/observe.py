"""Observe CPU dilution calls in the submission process and check them in the parent.

The trace is diagnostic evidence from the same process as the solution. It
cannot attest to execution by a deliberately tampering submission.
"""

import json
import math
import runpy
import sys
from functools import wraps
from pathlib import Path


def _snapshot(aerosol) -> dict:
    """Copy scalar values before the next in-place update."""
    particles, gas = aerosol.particles, aerosol.gas
    if (
        particles.distribution_type != "particle_resolved"
        or particles.population.shape != (1, 1)
    ):
        return {"error": "expected one particle-resolved slot in one box"}
    if gas.concentration.shape != (1, 1) or gas.partitioning.item():
        return {"error": "expected one non-partitioning gas"}
    return {
        "volume_m3": float(particles.volume.item()),
        "number_cm3": float(particles.slot_concentration_density.item()) / 1e6,
        "tracer_ug_m3": float(gas.concentration.item()) * 1e9,
        "mass_kg": float(particles.total_mass.item()),
    }


def _main() -> None:
    import particula as par

    output = Path.cwd() / "native.json"
    calls = []
    execute = par.dynamics.Dilution.execute

    @wraps(execute)
    def observe(self, aerosol, time_step, sub_steps=1, *, context=None):
        # Count even a failed call if the solution catches its exception.
        call = {}
        calls.append(call)
        strategy = self.dilution_strategy
        if type(strategy) is par.dynamics.DilutionStrategy and isinstance(
            aerosol, par.Aerosol
        ):
            call["before"] = _snapshot(aerosol)
            call["coefficient_per_s"] = float(strategy.coefficient)
        else:
            call["error"] = "expected native Aerosol and DilutionStrategy"

        result = execute(self, aerosol, time_step, sub_steps, context=context)
        if "before" in call:
            call["time_step_s"] = float(time_step)
            call["after"] = _snapshot(result)
        return result

    par.dynamics.Dilution.execute = observe
    sys.argv = ["solution.py"]
    try:
        runpy.run_path("solution.py", run_name="__main__")
    finally:
        output.write_text(json.dumps(calls, allow_nan=False), encoding="utf-8")


def _matches(value: object, expected: float, tolerance: float) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isclose(value, expected, rel_tol=tolerance)
    except OverflowError:  # An arbitrary JSON integer may not fit a float.
        return False


def check_native(case: dict, rows: list[dict], evidence: object) -> list[str]:
    """Compare an untrusted trace with the case and scientifically validated rows."""
    flows = case["flows_l_min"]
    times = case["times_min"]
    if not isinstance(evidence, list) or len(evidence) != len(flows):
        return [f"expected {len(flows)} native Dilution.execute calls"]

    errors = []
    for i, call in enumerate(evidence):
        label = f"native interval {i + 1}"
        if not isinstance(call, dict) or "error" in call:
            errors.append(f"{label}: expected native Aerosol and DilutionStrategy")
            continue
        duration = (times[i + 1] - times[i]) * 60
        coefficient = flows[i] / case["chamber_l"] / 60
        if not _matches(call.get("time_step_s"), duration, 1e-10):
            errors.append(f"{label}: incorrect time_step_s")
        if not _matches(call.get("coefficient_per_s"), coefficient, 1e-10):
            errors.append(f"{label}: incorrect coefficient_per_s")

        for side, row in (("before", rows[i]), ("after", rows[i + 1])):
            state = call.get(side)
            if not isinstance(state, dict) or "error" in state:
                errors.append(
                    f"{label} {side}: expected one resolved slot and one inert gas"
                )
                continue
            if not _matches(state.get("volume_m3"), case["sample_l"] / 1000, 1e-10):
                errors.append(f"{label} {side}: incorrect represented volume_m3")
            for key in ("number_cm3", "tracer_ug_m3", "mass_kg"):
                tolerance = 1e-10 if key == "mass_kg" else 1e-6
                if not _matches(state.get(key), row[key], tolerance):
                    errors.append(f"{label} {side}: {key} disagrees with results")
    return errors


if __name__ == "__main__":
    _main()
