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

## Run and grade

Read the session names from plan.json. Start a fresh T3 thread per name,
requesting Astra on Codex or Nemotron 3.5 Lightning Free on OpenCode as
specified in [the targets](../studies/__init__.py). Give each participant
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

## Independent review and local dashboard

After auditing the twelve sessions in a block, use its number from 1 to 5.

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
