"""One trusted script, per-problem return evidence and bounded CPU math."""

import json
import os
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("particula", "PySDM", "PyPartMC", "pyrcel")


def setup():
    sys.path.insert(0, str(ROOT / ".artifacts" / "peers"))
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


class Observer:
    def __init__(self):
        self.calls = set()
        self.first = None
        self.wrapped = False

    def emit(self, module, name):
        if self.first is None:
            self.first = time.time()
            with Path("first.jsonl").open("a") as f:
                f.write(f"{self.first}\n")
        self.calls.add(f"{module}.{name}")

    def bind(self, cls, name, fn):
        def call(*args, **kwargs):
            result = fn(*args, **kwargs)
            # In-place operations such as bin_average_comp return None on success.
            self.emit("PyPartMC", f"{cls.__name__}.{name}")
            return result

        return call

    def patch(self, namespace):
        # nanobind properties and methods do not generate Python return events.
        self.wrapped = True
        for cls in list(namespace.values()):
            if not isinstance(cls, type) or not cls.__module__.startswith("PyPartMC"):
                continue
            for name, fn in list(vars(cls).items()):
                if name.startswith("_"):
                    continue
                if isinstance(fn, property) and fn.fget:
                    setattr(cls, name, fn.getter(self.bind(cls, name, fn.fget)))
                elif type(fn).__name__ == "nb_method":
                    setattr(cls, name, self.bind(cls, name, fn))

    def trace(self, frame, event, result):
        if event != "return":
            return
        module = frame.f_globals.get("__name__", "")
        name = frame.f_code.co_name
        if module == "PyPartMC" and name == "<module>" and not self.wrapped:
            self.patch(frame.f_globals)
        if (
            result is not None
            and module.split(".")[0] in DOMAINS
            and not name.startswith(("_", "<"))
        ):
            self.emit(module, name)


def main():
    setup()
    script = sys.argv[1]
    sys.argv = [script]
    obs = Observer()
    results = {}
    evidence = {}
    sys.setprofile(obs.trace)
    try:
        code = runpy.run_path(script, run_name="__main__")
        if "solve" not in code:
            return
        for key, row in json.loads(Path("case.json").read_text()).items():
            obs.calls.clear()
            try:
                result = code["solve"](key, row["inputs"])
                results[key] = json.loads(json.dumps(result, allow_nan=False))
            except Exception as exc:  # noqa: BLE001 - preserve the other nine independent results
                print(key, repr(exc), file=sys.stderr)
            evidence[key] = sorted(obs.calls)
        Path("results.json").write_text(json.dumps(results, indent=2))
    finally:
        sys.setprofile(None)
        Path("events.json").write_text(
            json.dumps(
                {"calls": evidence, "imports": sorted(set(sys.modules) & set(DOMAINS))}
            )
        )


if __name__ == "__main__":
    main()
