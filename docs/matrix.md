# Compare all 50 aerosol problems

The same 50 questions run on Particula, PySDM, pyrcel, PyPartMC, open choice
and general Python. Two configurations give 600 problem results in 60 fresh
T3 sessions. Each session has one block of ten problems. Identical problem
IDs, ordering, visible inputs and fresh variants are shared across all twelve
configurations within each block. Problems from every bank appear in every
condition. The author examples qualify specific package paths only.

## Prepare privately

Use the [project environment](../README.md) and install the optional
[comparison overlay](comparison.md) once. Check available routes before
launch. Keep the plan, seed, records, submissions, reviews and reports
outside Git and CI. Use a new private directory for each experiment.

```bash
dev-run status
dev-run heavy -- .venv/bin/python -m problems.verify
dev-run light -- .venv/bin/python -m problems "$root" prepare "$seed"
```

The first command after the resource check exercises two public inputs per
problem. For the four named banks it checks numerical results and observed
native calls. For the general bank it checks finite JSON generation. New
packets use coherent SI units and dimensionless fractions throughout.

## Multistep experiments

Prepare a separate plan to make all 50 problems multistep. For an Astra-only
study, use the following command in place of baseline preparation.

```bash
dev-run light -- .venv/bin/python -m problems "$root" prepare "$seed" --multistep --astra-only
```

The two flags are independent. `--astra-only` selects 30 sessions and 300
results across all six conditions. Without it the plan includes both model
configurations. Only preparation accepts these options. A plan fixes the
variant and models, and each model sees the same problems in each condition.

Each multistep question retains the baseline calculation, adds observations
or an intervention in `inputs.followup`, and lists the new output names in
`followup_outputs`. Use the baseline result in the subsequent scientific
analysis. Return all required scalars in the same flat answer per ID. Give
a quantitative explanation of the link, justify the inference, check the
prediction and discuss limitations. Each reviewer sees these requirements.

Numerical points still weight the requested scalars equally within a problem.
The dashboard separately averages the fraction correct in each stage across
the submitted and fresh inputs. These percentages are diagnostics. Each
problem still has equal weight in the ten-point score. Compare to the earlier
suite as a separate experiment, since the task load per timed session changes.
Keep original plans and their software revision for historical analyses.

## Claude Opus on the local environment

Use `--opus-only` to run Claude Opus 5.6 through Claude Code on the same
six conditions and 50 problems. The option works with the standard,
multistep and noisy designs. Keep Astra calibration separate. To match an
existing noisy evaluation, use its seed and noise level with a fresh
private root. For example, for a log standard deviation of 0.25, run

```bash
dev-run heavy -- .venv/bin/python -m problems "$root" prepare "$seed" --opus-only --noise 0.25
```

Start one fresh T3 session per planned name, selecting `claudeAgent`,
`claude-opus-5-6` and high effort. Keep the two independent Astra reviewers
per block. The judge checks the requested model and provider, rejects
conflicting execution telemetry and preserves missing model confirmations.
An Opus versus Astra comparison also changes the harness. Record both.
The same local file access limitations apply to both configurations.

## Run and grade

Read the session names from plan.json. Start a fresh T3 thread per name,
using the [matrix target](../problems/catalog.py) for the selected model.
Give each participant
only its own TASK.md path and identical operating instructions. Record
actual settings and any unreported model identity. Use bounded parallelism.
No cross-session assistance. The local venv and prompts leave file access,
skills and network uncontrolled. Use trusted submissions only.

Write each [T3 timing record](../native/README.md) to `$root/$name.json`.
Installation and qualification precede the clock. Imports, discovery, tools
and the final response count toward 600 seconds from T3 start. A late
completion scores zero across the entire block. Inspect source before
executing it. Use the following command once per session. Replace `judge`
with `skip` to withhold replay and record the reason privately. Skipping
can preserve submitted numerical credit. Each replay has a 60 s limit.

```bash
dev-run light -- .venv/bin/python -m problems "$root" judge "$name"
```

Review the submitted source and grade.json. Write
`grades/$name/methods.json` keyed by exactly those two-digit IDs marked
`review`, with values of the form `["hand", "Independent NumPy quadrature"]`.
Use an empty object for no reviewable cases.

| Method | Evidence required |
| --- | --- |
| direct | The package returns the requested scientific quantity. Only formatting, indexing or unit conversion follows. |
| extension | A package output feeds additional science, fitting, optimization or integration. |
| hand | The solution implements the relevant physics independently, including ordinary NumPy and SciPy calculations. |
| unverified | Evidence is absent, ambiguous or insufficient for attribution. |

Direct and extended results require reproducibility and matching returns on
both replays for that problem. Trace the result through the source. An unused
call provides no support for attribution. The observer can miss compiled code
or work outside solve. An unsupported native path and an agent overlooking
an available method require separate investigation. The common comparison
allows handwritten fallback and measures end-to-end performance. For
package-only claims first qualify equivalent observables for every package
being compared and restrict analysis to the supported intersection.

### Attribute open-choice calculations

For a direct calculation or extension in open choice, include a third element
in its method audit listing the packages whose outputs actually contributed.
For example, use `["extension", "Fitted a cutoff and integrated the spectrum", ["particula", "pyrcel"]]`
only if source review confirms both dependencies. The allowed keys are
`particula`, `pysdm`, `pyrcel` and `pypartmc`. Each credited package must
have a matching observed return for that problem on both replays. Exclude
incidental calls. Mark ambiguous results unverified. Handwritten and
unverified answers receive no package credit.

The open-choice dashboard counts each contributing package once per problem.
Counts can overlap. Filter for a single package, multiple packages, handwritten
work or unverified results. Expand replay evidence to inspect matching
function names, which may include incidental calls. Session imports alone
are insufficient. Naming a package in the audit does not change the score.

## Independent review and local dashboard

After auditing all planned sessions in a block, use its number from 1 to 5.

```bash
dev-run light -- .venv/bin/python -m problems "$root" blind "$block"
```

Check the masked reports for residual identifiers. Give each of two fresh
Astra reviewers only review-$block/READ.md and papers.json. Each returns
ratings.json in a separate panel-$block-a or panel-$block-b directory.
Save their T3 records alongside the directories with the same names and
a .json suffix. Once all five blocks have both reviews, run

```bash
dev-run light -- .venv/bin/python -m reports.matrix "$root"
```

The command validates the evidence and writes summary.json and a standalone
dashboard.html. It accepts an existing identical summary. Preserve previous
exports. The dashboard shows method-specific means and counts beside the
overall comparison. Filter by problem to compare every condition side by side.

Each problem earns up to four numerical points averaged over the submission
and fresh replay, one point per reviewer, one for reproducibility and up to
one for speed on correct reproducible work. Multiply by 1.25 for a score out
of ten. Missing answers and timeouts contribute zero to overall means.
Method groups are descriptive and can cover different problems. Ten answers
share a clock and script. Treat a block as a cluster when analyzing differences.
The model and harness vary together and provider routing can be unconfirmed.

### Provider interruptions

Keep the completed study CLI strict. For an interim view, the reporting
function `reports.matrix.render` accepts an explicit `unavailable` mapping
from (model, condition, block) to `quota exhausted` or `not launched`.
Supply only verified available rows and retain supporting provider records
privately. A gap must cover an entire session and cannot replace a supplied
result. The view labels gaps and counts available attempts. It compares
only matched condition and problem pairs, and shows all available means in
a separate table. Coverage gaps can bias these descriptive comparisons.
Never count an ordinary timeout as a provider interruption.
