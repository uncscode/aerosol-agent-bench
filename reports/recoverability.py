"""Separate structural identification, noisy evidence and participant choices."""

import argparse
import json
from collections import Counter
from math import expm1, log, sqrt
from pathlib import Path

import numpy as np

from aeroagentbench.evaluation import read_json
from problems.catalog import packet
from problems.discovery import PAIRS, extend
from problems.inference import PREDICTIONS
from problems.session import plan, summary

from .resolution import log_posterior, quadrature


def normalized(chamber, anchor):
    value = abs(anchor)
    r = value / (chamber["scale"] + value)
    n = (0.5 + r) * 1e9
    m = (0.5 + r) * 1e-8
    return np.array(chamber["observed"]) / [n, n, m, m, 1e-8]


def invert_exact(ratios):
    """Recover rates from noiseless observations only. Never fit this to noise."""
    n300, n900, m600, _, t900 = ratios
    z = 1 / n300 - 1
    # (1/n900-1)/z = 1+u+u^2 with u=exp(300*(D+W)).
    u = (sqrt(4 * (1 / n900 - 1) / z - 3) - 1) / 2
    loss = log(u) / 300
    d = -log(t900) / 900
    c = z * (loss / expm1(300 * loss) if loss else 1 / 300) - loss
    return np.array([d, loss - d, c, -log(m600) / 600 - loss])


def check_route(chamber, anchor, truth):
    """Propagate inferred noiseless rates without access to the generating rates."""
    rates = invert_exact(normalized(chamber, anchor))
    code = sum(1 << i for i, x in enumerate(rates) if x > 1e-8)
    ratio = abs(anchor) / (chamber["scale"] + abs(anchor))
    n0 = (0.5 + ratio) * 1e9
    m0 = (0.5 + ratio) * 1e-8
    n900 = chamber["observed"][1] / n0
    m900 = chamber["observed"][3] / m0
    projected = []
    for d, w, c, e in (rates, rates * chamber["multipliers"]):
        total = d + w
        # Reciprocal number obeys a linear ODE. This also handles zero loss.
        gain = expm1(1800 * total)
        reciprocal = (1 + gain) / n900 + c * (gain / total if total else 1800)
        projected.extend((n0 / reciprocal, m0 * m900 * np.exp(-1800 * (total + e))))
    if code != truth["pair_code"] or not np.allclose(
        projected, [truth[k] for k in PREDICTIONS], rtol=1e-8, atol=0
    ):
        raise ValueError("Noiseless reconstruction failed")


def audit(root, order=48, *, records=None):
    """Read completed, sealed studies. Keep answers and per-case ranks private."""
    rows = summary(root) if records is None else records
    runs = plan(root)
    grid = quadrature(order)
    by_id = {}
    choices = Counter()
    credible = 0
    for name, run in runs.items():
        scored = any(
            row["arm"] == run["arm"]
            and row["block"] == run["block"]
            and row["status"] == "scored"
            for row in rows
        )
        attempted = set()
        for i, folder in enumerate((root / name, root / "grades" / name / "1")):
            cases, truth = packet(run, i)
            if not scored or not (folder / "results.json").is_file():
                answers = {}
            else:
                answers = read_json(folder / "results.json")
            for key, case in cases.items():
                k = (key, i)
                if k not in by_id:
                    ch = case["inputs"]["chamber"]
                    anchor = truth[key][ch["anchor"]]
                    exact, _ = extend(key, run["problems"][key][i], truth[key], 0)
                    check_route(exact, anchor, truth[key])
                    # No hidden label enters the posterior calculation.
                    z = np.log(normalized(ch, anchor)) @ grid[0]
                    log_p = log_posterior(z[None, :], ch["sigma"], grid)[0]
                    indices = np.argsort(-log_p)
                    ranked = np.array(PAIRS)[indices].tolist()
                    pos = ranked.index(truth[key]["pair_code"])
                    credible += int(np.exp(log_p[indices[:pos]]).sum() < 0.95)
                    by_id[k] = (ranked[0], pos + 1)
                best, rank = by_id[k]
                answer = answers.get(key) if isinstance(answers, dict) else None
                claim = answer.get("pair_code") if isinstance(answer, dict) else None
                if i == 0 and type(claim) in (int, float) and abs(claim) < 1e100:
                    attempted.add(key)
                if key not in attempted or claim not in PAIRS:
                    choices["missing_or_invalid"] += 1
                elif claim == best:
                    choices["best_and_true" if rank == 1 else "best_but_misled"] += 1
                else:
                    choices[
                        "other_and_true"
                        if claim == truth[key]["pair_code"]
                        else "other_and_wrong"
                    ] += 1
    return {
        "distinct_chambers": len(by_id),
        "noiseless_verified": len(by_id),
        "truth_in_95pct_set": credible,
        "truth_rank_counts": dict(
            sorted(Counter(rank for _, rank in by_id.values()).items())
        ),
        "attempt_choices": dict(choices),
        "order": order,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--order", type=int, default=48)
    args = p.parse_args()
    print(json.dumps(audit(args.root.resolve(), args.order), indent=2))
