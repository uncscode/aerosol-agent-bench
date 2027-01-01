"""Estimate pair identification from the five readings under the chamber prior.

Normalize each channel by its known initial concentration. The dose cancels
because the coagulation coefficient scales inversely with initial number.
This diagnostic assumes the deterministic stage was solved exactly.
"""

import argparse
import json

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from scipy.stats import binomtest

from problems.discovery import NOISE, PAIRS

# Common gain plus independent readout error, divided by sigma squared.
CHOLESKY = np.linalg.cholesky(np.eye(5) + 0.25)


def signals(pair, rates):
    """Noiseless log ratios for a batch of active rate pairs."""
    active = [i for i in range(4) if pair & (1 << i)]
    full = np.zeros((len(rates), 4))
    full[:, active] = rates
    d, w, c, e = full.T
    loss = d + w
    mass = loss + e

    def number(t):
        exposure = np.full(len(loss), float(t))
        np.divide(-np.expm1(-loss * t), loss, out=exposure, where=loss > 0)
        return -loss * t - np.log1p(c * exposure)

    return np.column_stack(
        (number(300), number(900), -600 * mass, -900 * mass, -900 * d)
    )


def quadrature(order):
    """Return whitened response grids and weights in the public pair order."""
    lo, hi = np.log([0.00015, 0.0012])
    # Product Gaussian quadrature under the independent log-uniform priors.
    nodes, weights = np.polynomial.legendre.leggauss(order)
    grid = np.exp(lo + (hi - lo) * (nodes + 1) / 2)
    trials = np.array(np.meshgrid(grid, grid)).reshape(2, -1).T
    log_weights = np.log(np.outer(weights, weights).ravel() / 4)
    whiten = np.linalg.inv(CHOLESKY.T)
    models = [signals(pair, trials) @ whiten for pair in PAIRS]
    return whiten, models, log_weights


def log_posterior(whitened, sigma, grid):
    """Marginalize both unknown rates with equal prior probability per pair."""
    _, models, log_weights = grid
    evidence = np.column_stack(
        [
            logsumexp(
                log_weights - cdist(whitened, m, "sqeuclidean") / (2 * sigma**2), axis=1
            )
            for m in models
        ]
    )
    return evidence - logsumexp(evidence, axis=1, keepdims=True)


def simulate(sigma, seed, per_pair=1000, order=24):
    """Classify fresh draws by marginal likelihood, integrating both rates."""
    if sigma not in NOISE or per_pair < 1 or order < 2:
        raise ValueError(
            "Expected a supported sigma, positive sample and quadrature order >= 2"
        )
    rng = np.random.default_rng(seed)
    lo, hi = np.log([0.00015, 0.0012])
    grid = quadrature(order)
    whiten = grid[0]
    counts = []
    for pair in PAIRS:
        rates = np.exp(rng.uniform(lo, hi, size=(per_pair, 2)))
        measurements = signals(pair, rates) @ whiten + rng.normal(
            0, sigma, (per_pair, 5)
        )
        hits = np.zeros(len(PAIRS), int)
        for i in range(0, per_pair, 128):
            evidence = log_posterior(measurements[i : i + 128], sigma, grid)
            hits += np.bincount(np.argmax(evidence, axis=1), minlength=len(PAIRS))
        counts.append(hits.tolist())
    correct = np.diag(counts)
    intervals = [
        binomtest(int(k), per_pair).proportion_ci(method="wilson") for k in correct
    ]
    return {
        "sigma": sigma,
        "seed": seed,
        "cases_per_pair": per_pair,
        "order": order,
        "pairs": list(PAIRS),
        "rows_true_columns_predicted": counts,
        "recall_wilson95": [[float(ci.low), float(ci.high)] for ci in intervals],
        "balanced_accuracy": float(correct.mean() / per_pair),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--per-pair", type=int, default=1000)
    p.add_argument("--order", type=int, default=24)
    p.add_argument("sigma", type=float, nargs="+", choices=NOISE)
    args = p.parse_args()
    print(
        json.dumps(
            [simulate(s, args.seed, args.per_pair, args.order) for s in args.sigma],
            indent=2,
        )
    )
