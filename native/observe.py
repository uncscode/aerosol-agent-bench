"""Run a script and record successful Particula CPU wall and dilution calls."""

import json
import math
import runpy
import sys
from functools import wraps
from inspect import signature
from numbers import Real
from pathlib import Path
from time import time


def _close(actual, expected) -> bool:
    if type(actual) not in (int, float) or not isinstance(expected, Real):
        return False
    try:
        return (
            not isinstance(expected, bool)
            and math.isfinite(actual)
            and math.isfinite(expected)
            and math.isclose(actual, expected, rel_tol=1e-7, abs_tol=1e-20)
        )
    except OverflowError:
        return False


def matches(records, kind, args, value) -> bool:
    """Require all inputs and the result to agree in one scalar record."""
    if not isinstance(records, list) or kind not in ("wall", "dilution"):
        return False
    arity = 4 if kind == "wall" else 3
    if len(args) != arity:
        return False
    return any(
        isinstance(record, dict)
        and record.get("kind") == kind
        and isinstance(record.get("args"), list)
        and len(record["args"]) == arity
        and _close(record.get("value"), value)
        and all(_close(a, b) for a, b in zip(record["args"], args, strict=True))
        for record in records
    )


def _main() -> None:
    import numpy as np
    from particula import dynamics
    from particula.dynamics import dilution
    from particula.dynamics.properties import wall_loss_coefficient as wall

    output = Path.cwd() / "native.json"
    first = Path.cwd() / "first.jsonl"
    records = []

    def observe(kind, function):
        parameters = signature(function)

        @wraps(function)
        def observed(*args, **kwargs):
            result = function(*args, **kwargs)
            timestamp = time()
            inputs = parameters.bind(*args, **kwargs).args
            arrays = np.broadcast_arrays(*inputs, result)
            if any(np.iscomplexobj(array) for array in arrays):
                return result
            for row in zip(*(array.flat for array in arrays), strict=True):
                *arguments, value = map(float, row)
                if not (math.isfinite(value) and all(map(math.isfinite, arguments))):
                    continue
                if not records:
                    with first.open("a", encoding="utf-8") as stream:
                        stream.write(f"{timestamp}\n")
                records.append(
                    {
                        "kind": kind,
                        "args": arguments,
                        "value": value,
                        "time": timestamp,
                    }
                )
            return result

        return observed

    # Particula 0.6.0 also re-exports the wall function from dynamics.
    observed_wall = observe("wall", wall.get_spherical_wall_loss_coefficient)
    wall.get_spherical_wall_loss_coefficient = observed_wall
    dynamics.get_spherical_wall_loss_coefficient = observed_wall
    dilution.get_dilution_step = observe("dilution", dilution.get_dilution_step)

    sys.argv = sys.argv[1:]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        output.write_text(json.dumps(records, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    _main()
