"""Power for one 900 s tracer reading with an exactly known initial value.

Swap a wall loss for equal ventilation, holding other processes fixed.
Only ventilation removes tracer. This simple contrast does not estimate
multi-process identification accuracy or the agent's expected score.
"""

import argparse
import json
from math import hypot, isfinite

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import binomtest

TIME_S = 900
VENTILATION_S_INV = 0.0004
ALPHA = 0.05
CRITICAL = float(ndtri(1 - ALPHA))


def _sd(sigma):
    if not isfinite(sigma) or sigma <= 0:
        raise ValueError("Expected a positive finite log standard deviation")
    return hypot(sigma, sigma / 2)


def power(sigma):
    """Probability of rejecting zero ventilation under the specified swap."""
    return float(ndtr(VENTILATION_S_INV * TIME_S / _sd(sigma) - CRITICAL))


def simulate(sigma, seed, trials=20000):
    """Test independent simulated chambers against the fixed analytical cutoff."""
    if type(trials) is not int or trials <= 0:
        raise ValueError("Expected a positive integer number of trials")
    threshold = CRITICAL * _sd(sigma)
    null, alternative = np.random.SeedSequence(seed).spawn(2)

    def cohort(stream, ventilation):
        rng = np.random.default_rng(stream)
        gain = rng.normal(0, sigma / 2, trials)
        readout = rng.normal(0, sigma, trials)
        log_depletion = ventilation * TIME_S - gain - readout
        hits = int(np.count_nonzero(log_depletion > threshold))
        ci = binomtest(hits, trials).proportion_ci(method="wilson")
        return {
            "detections": hits,
            "trials": trials,
            "rate": hits / trials,
            "wilson95": [float(ci.low), float(ci.high)],
        }

    return {
        "sigma": sigma,
        "seed": seed,
        "threshold": threshold,
        "power": power(sigma),
        "null": cohort(null, 0),
        "alternative": cohort(alternative, VENTILATION_S_INV),
    }


def main():
    from .discovery import NOISE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--trials", type=int, default=20000)
    args = parser.parse_args()
    streams = np.random.SeedSequence(args.seed).spawn(len(NOISE))
    report = {
        "scope": __doc__,
        "rule": "Reject zero ventilation if log(T0/Tobs) exceeds threshold",
        "alpha": ALPHA,
        "time_s": TIME_S,
        "ventilation_s_inv": VENTILATION_S_INV,
        "seed": args.seed,
        "rows": [
            simulate(sigma, int(stream.generate_state(1)[0]), args.trials)
            for sigma, stream in zip(NOISE, streams, strict=True)
        ],
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
