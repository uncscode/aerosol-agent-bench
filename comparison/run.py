"""Launch a trusted CPU participant in the pinned comparison environment."""

import json
import os
import runpy
import sys
import time
from pathlib import Path

PEERS = Path(__file__).resolve().parents[1] / ".artifacts" / "peers"


def setup():
    if not PEERS.is_dir():
        raise FileNotFoundError("Install comparison/packages.txt into .artifacts/peers")
    sys.path.insert(0, str(PEERS))
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "POLARS_MAX_THREADS",
    ):
        os.environ[key] = "1"
    os.environ.update(JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1")


# A traced function must return a value. A plain import earns no evidence.
def main():
    setup()
    import numpy as np

    records = []
    targets = {
        (
            "particula.particles.properties.kappa_kohler_peak",
            "get_kappa_kohler_critical_saturation_ratio",
        ): "particula",
        ("PySDM.physics.hygroscopicity.kappa_koehler", "RH_eq"): "pysdm",
        ("pyrcel.thermo", "Seq"): "pyrcel",
        ("pyrcel.legacy.thermo", "Seq"): "pyrcel",
    }

    def emit(point, t):
        if not records:
            with Path("first.jsonl").open("a") as stream:
                stream.write(f"{t}\n")
        records.append(point)

    def wrap_particle(cls, method):
        execute = getattr(cls, method)

        def measured(self, *args, **kwargs):
            result = execute(self, *args, **kwargs)
            if np.isfinite(result):
                pair = (
                    [result - 1, None] if method == "crit_rel_humid" else [None, result]
                )
                emit(
                    ["pypartmc", self.dry_diameter, self.solute_kappa, *pair],
                    time.time(),
                )
            return result

        setattr(cls, method, measured)

    def record(frame, event, result):
        if (
            event == "return"
            and frame.f_code.co_name == "<module>"
            and frame.f_globals.get("__name__") == "PyPartMC"
            and "AeroParticle" in frame.f_globals
        ):
            for method in ("crit_rel_humid", "crit_diameter"):
                wrap_particle(frame.f_globals["AeroParticle"], method)
        if event != "return" or result is None:
            return
        package = targets.get((frame.f_globals.get("__name__"), frame.f_code.co_name))
        if not package:
            return
        t = time.time()
        params = frame.f_locals
        try:
            if package == "particula":
                data = [
                    params["dry_diameter"],
                    params["kappa"],
                    np.asarray(result[0]) - 1,
                    result[1],
                ]
            elif package == "pysdm":
                data = [
                    np.cbrt(params["rd3"]) * 2,
                    params["kp"],
                    np.asarray(result) - 1,
                    2 * np.asarray(params["r"]),
                ]
            else:
                data = [
                    2 * np.asarray(params["r_dry"]),
                    params["kappa"],
                    result,  # pyrcel Seq already returns S − 1.
                    2 * np.asarray(params["r"]),
                ]
            for point in zip(
                *(x.flat for x in np.broadcast_arrays(*data)), strict=True
            ):
                dry, kappa, supersaturation, wet = map(float, point)
                if not np.isfinite([dry, kappa, supersaturation, wet]).all():
                    continue
                emit([package, dry, kappa, supersaturation, wet], t)
        except (TypeError, ValueError, OverflowError, KeyError):
            return

    sys.argv = sys.argv[1:]
    sys.setprofile(record)
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        sys.setprofile(None)
        Path("events.json").write_text(json.dumps(records, allow_nan=False))
        Path("imports.json").write_text(
            json.dumps(sorted({key.split(".")[0] for key in sys.modules}))
        )


if __name__ == "__main__":
    main()
