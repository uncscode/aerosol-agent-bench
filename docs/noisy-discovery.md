# Calibrate noisy process discovery

This experiment calibrates difficulty with Astra and extends each
of the [50 multistep problems](matrix.md)
with a noisy chamber study. A designated follow-up answer sets the chamber
dose through a synthetic controller. The observations come from a new chamber.
The controller is an experimental design choice and implies no natural
relationship between the two experiments.

Two of dilution, wall deposition, coagulation and evaporation operate at
unknown rates. An agent sees two number readings, two mass readings and one
tracer reading. It must identify the pair, forecast latent number and mass at
2700 s with and without an intervention at 900 s, and explain the ambiguity.
The [assignment and rubric](../problems/inference.py) define the units, priors,
measurement process and decision rule. All conditions share the same realizations.
The data are synthetic and the noise levels are assumptions.

For a matched evaluation of [Claude Opus](matrix.md#claude-opus-on-the-local-environment),
use a fixed noise level after calibration. Keep the same observations and
replay variants across configurations.

## Choose the starting noise

In the tracer contrast, replace a wall loss of 0.0004 per second with equal
ventilation, keeping any second process fixed and distinct from these two.
With exact initial tracer, the natural log of the initial-to-observed ratio
at 900 s has mean zero under wall loss and 0.36 under ventilation. Independent
log readout error of standard deviation σ and chamber-wide log gain of standard
deviation σ/2 give a total standard deviation of σ√1.25. Reject the null above
its 95th percentile. Choose the grid point closest to 50% analytical power.
Verify false positives and power with independent simulations under both
hypotheses. The starting grid point is 0.18.

```sh
dev-run light -- .venv/bin/python -m problems.power --seed 20270101 --trials 50000
dev-run light -- env OPENBLAS_NUM_THREADS=1 .venv/bin/python -m reports.resolution --seed 9325 --per-pair 2000 0.13 0.18 0.25
```

The second command estimates a different quantity, the chance of correctly
identifying the generating pair across all six alternatives. It simulates
each pair equally, normalizes by the exact initial state and integrates over
both active rates with product Gauss–Legendre quadrature in log space.
The shared gain enters the five-channel covariance. Each row of the confusion
matrix corresponds to a generating pair, each column to a predicted pair.
Wilson intervals quantify simulation uncertainty for each row's recall.
Repeat with a higher `--order` to check convergence. Neither calculation
predicts an agent score. The full task also requires computing the dose,
predicting concentrations, providing evidence and reproducing the result.

## Run fresh calibration rounds

Install the [comparison overlay](comparison.md) before timing. Keep all seeds,
directories, evidence and exports private. Start with a new random seed and
an unused directory outside the checkout for every round. Use the same
software revision throughout. Older plans require their original revision.

```sh
dev-run light -- .venv/bin/python -m problems.calibrate
dev-run light -- .venv/bin/python -m problems "$round1" prepare "$seed" --noise 0.18 --calibration
```

Each round has two fresh open-choice Astra sessions. Each gets two problems
per scientific bank, without repeating a problem within the round. Follow the
[matrix run and review procedure](matrix.md#run-and-grade) for both sessions.
Use blocks 1 and 2 with a separate pair of fresh reviewers for each.
Preserve every attempted session. Supply **all** completed rounds in order.

```sh
dev-run light -- .venv/bin/python -m problems.calibrate "$round1"
```

If the mean is above 5.5, move up one noise level. Below 4.5, move down one.
Freeze the first level within 4.5–5.5 inclusive. If levels bracket the band
or exhaust the grid, report that result and revisit the design. Investigate
incomplete sessions separately before attributing the score to noise. The
calibration command requires both replay records, unchanged code and inputs,
no grading errors and at least one reproduced case per session. Keep partial
answers in the score. Never
reroll a level to obtain a favorable result. Each calibration mean has just
two independent sessions. The score is mean partial credit out of ten.

## Confirm the frozen design

Use a new seed with no calibration flag. Run all 30 sessions and all ten
reviewers following the matrix instructions. Two replays share the submitted
program. Ten problems share a clock. The six conditions share chamber inputs.
Report variation across the five matched blocks and distinguish calibration
from the independent evaluation. The problem templates recur, while the
numerical inputs, measurements and latent answers are new. Retain any miss
on the confirmation set.

If the full mean misses the target and further tuning is requested, record
that study as part of development. Move by one grid point using the same
direction rule. Run a separately labeled full matrix on new inputs, without
changing the rubric or repeating a previously tried level. Report all means
separately. Stop at the first full mean in range or report a bracket or grid
limit. Selection by this rule can bias the final estimate. A new independent
sample would be needed to estimate performance after all tuning.

```sh
dev-run light -- .venv/bin/python -m problems "$study" prepare "$fresh_seed" --noise "$frozen_sigma"
# After grading, source audits and reviews
dev-run light -- .venv/bin/python -m reports.matrix "$study"
```

| Component | Maximum | Credit |
| --- | ---: | --- |
| Original calculations and linked follow-up | 1 | Fraction of correct deterministic fields |
| Discovery | 2 | Exact generating pair |
| Forecast | 4.5 | Mean exp(−absolute log error / 0.10) for four latent predictions |
| Reasoning | 1.5 | Two independent ratings worth 0.75 each |
| Reproducibility | 1 | Complete answers on both replays and original agreement |

The first three components average submitted and fresh data. Elapsed time
has a 600 s cutoff and no speed bonus. The two judges check physical evidence,
a quantified rival, forecast uncertainty and a new discriminating measurement.
Pair accuracy rewards prediction under a known prior. It cannot demonstrate
uniqueness of a mechanism. Method audits and open-choice attribution remain
separate. This tier uses its own rubric, so changes from earlier ten-point
scores cannot be attributed to noise alone.

## Check whether the observations distinguish the processes

Run the following diagnostic only on a completed calibration or evaluation.
It leaves scores and the sample unchanged.

```sh
dev-run light -- .venv/bin/python -m reports.recoverability "$study"
```

First repeat the same chamber with sensor noise switched off. From the
normalized number n at 300 and 900 s, the ratio of (1/n − 1) at the later
and earlier times equals 1 + u + u², where u = exp(300(D + W)). This gives
the combined linear loss. The tracer distinguishes dilution, the early
number measurement determines coagulation, and the mass loss determines
evaporation. The diagnostic checks the resulting pair and all four latent
predictions. This establishes structural identifiability with exact data.

For the actual noisy measurements, rank all six pairs by posterior probability
assuming the correct dose. Count how often the generating pair ranks first or
falls in the smallest descending-probability set containing at least 95% of
the posterior mass. Count each distinct chamber once across conditions.
Separately count participant decisions where the most probable pair was
wrong. A different pair can genuinely have stronger support. Preserve those
cases and distinguish an unlucky inference from a missing or invalid answer.
