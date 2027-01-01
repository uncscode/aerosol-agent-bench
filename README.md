# AeroAgentBench

AeroAgentBench evaluates scientific correctness, reproducibility and human
intervention in aerosol modeling tasks. T3 Code manages the agent thread,
harness and model. The local Python CLI prepares tasks, replays trusted
submissions, checks the science and records a separate review.

The [ten-puzzle pilot](docs/puzzle-pilot.md) pairs Opus and Gemini Carbon
as opposing problem designers. Astra solves the revised tasks. Two blinded
reviews assess quantitative claims alongside original and unseen replays.

The [noisy discovery experiment](docs/noisy-discovery.md) adds competing
processes, incomplete measurements and intervention forecasts to all 50
problems. It separates power analysis, Astra calibration and a fresh
six-condition evaluation.

The [50-problem comparison](docs/matrix.md) tests every problem under four
named packages, open choice and general Python. Use the
[local Opus workflow](docs/matrix.md#claude-opus-on-the-local-environment)
to evaluate Claude Opus 5.6 on the same inputs as Astra.
The local dashboard separates handwritten physics, calculations
extending package outputs and direct package calculations. The open-choice
view identifies contributing packages per answer and shows observed functions
from both replays. Use the [multistep variant](docs/matrix.md#multistep-experiments)
for linked inference and prediction with separate accuracy by stage.

All new problem inputs and outputs use SI units and dimensionless fractions.
Retain the original software revision and environment for older packets.
Historical runs use their original units and must be analyzed separately.

The public regression suite has **24 cases in three task families**. Eight inputs per
family exercise variations of the same scientific question. Treat them as
related cases when analyzing results.

| Task | What the judge checks |
| --- | --- |
| [Dilution](tasks/dilution/prompt.md) | Native Particula CPU execution, changing flow rates, particle number, inert tracer and mass per survivor |
| [Lognormal mixtures](tasks/lognormal/prompt.md) | Number, area and mass moments of spherical particles across different modes |
| [Mechanism inference](tasks/inference/prompt.md) | All compatible combinations of dilution, wall loss and coagulation, including when the observations cannot identify a kernel |

**Use only trusted code and public inputs.** The agent and replayed scripts
have ordinary local access. The virtual environment pins dependencies. Global
skills, files, other runs and network access remain uncontrolled. Keep private
tasks, answers and transcripts outside the checkout and CI. These development
cases cannot establish the effect of Helper or differences between harnesses.

## Harder process-discovery studies

The [process-discovery challenge](studies/README.md) adds noisy observations,
competing mechanisms and intervention forecasts. Calibrate measurement
difficulty separately, then compare matched blocks with numerical judges
and two anonymous report reviews on a ten-point scale.

The [timed Particula challenge](native/README.md) adds verified native process
use, a ten-minute completion cutoff, separate replay timing and a breakdown
of scientific accuracy, process discovery, package use, reproducibility and speed.

The [matched activation pilot](docs/comparison.md) compares four named packages,
an open-choice condition and general Python on equilibrium activation and
noisy coating inference. It uses an optional dependency overlay.

Install and verify all required packages once before launching timed T3
sessions. This environment preparation is outside the session deadline,
first native call timer, speed score and replay limit. In-session setup
includes imports, API discovery and task-specific configuration. If a
dependency is missing, fix the environment outside the timed session and
record the interrupted attempt as a provisioning issue before restarting.

## Run the public checks

Run from the repository root on Linux. On machines without the workstation's
`dev-run` resource wrapper, run the commands following `--` directly.
The project uses Python 3.12 and Particula 0.6.0.

```bash
dev-run heavy -- uv sync --locked --python 3.12
dev-run heavy -- .venv/bin/python -m pytest -q
dev-run light -- .venv/bin/python -m aeroagentbench list
dev-run heavy -- .venv/bin/python -m aeroagentbench suite smoke .artifacts/smoke
```

Use a new output directory each time. The smoke command generates example
submissions and checks each against its original input and a second public
input. Expect 24 automated passes marked `needs_review`. The examples test
the software only. Fixture prose may describe a particular case. No agent
launch, expert score or model usage is implied. CI runs only public tests.

## Run one T3 attempt

```bash
root="$HOME/.local/state/aeroagentbench/trial"
dev-run light -- .venv/bin/python -m aeroagentbench prepare "$root/attempt" --case dilution-01
```

Give the resulting `TASK.md` to a fresh T3 thread. Select the harness, model
and settings in T3. The task gives the absolute Python interpreter and working
directory. Check actual use in the transcript. Have the agent produce
`solution.py`, `results.json`, `figure.png` and `interpretation.md`. Inspect
the script before permitting it to execute locally.

```bash
dev-run light -- .venv/bin/python -m aeroagentbench judge "$root/attempt" \
  --case dilution-01 --out "$root/judgment"
```

The default case is `dilution-01`. Supply the same case ID at both steps.
Repeat `--variant PATH` to add public inputs. Every replay starts in a fresh
directory with the script and case only. The default timeout is 30 seconds
per replay. A timeout stops further replays for that submission. Inspect
`report.json`, the original files in `submitted/`, and evidence in `base/`
and `variant-1/`. Replay time measures only Python execution.

## Coordinate a batch

Prepare a seeded order and separate directories for each scheduled attempt.
The default is one repetition of every public case. Use repeated `--case ID`
options for a subset. T3 launches are separate from preparation and grading.

```bash
batch="$HOME/.local/state/aeroagentbench/batch-001"
dev-run light -- .venv/bin/python -m aeroagentbench suite prepare "$batch" --seed 42 --repeat 2
```

Follow `plan.json` in order. Start a fresh T3 thread with each run's
`attempt/TASK.md`. After the thread finishes, inspect its code and record
the outcome once. Set `run_id` to the plan entry and `thread_link` to the
link returned by T3. Add `--provider`, `--model` (verified executed model),
`--elapsed` (seconds) and `--notes` when available. Preserve settings, routing,
token usage, costs and interventions privately alongside the transcript.

```bash
dev-run light -- .venv/bin/python -m aeroagentbench suite record "$batch" "$run_id" \
  --thread "$thread_link" --outcome submitted
dev-run heavy -- .venv/bin/python -m aeroagentbench suite judge "$batch"
dev-run light -- .venv/bin/python -m aeroagentbench suite summary "$batch"
```

- Record `no_submission` for a completed attempt without a submission and
  `infra_error` for a failed environment. Unrecorded attempts stay pending.
  The summary keeps these distinct from scientific failures.
- Use a single coordinator to run the judge. It evaluates recorded submissions
  sequentially, retains failed results and resumes without repeating completed
  work. For an interrupted smoke batch, the same command also generates
  missing fixtures. A failed fixture is recorded as `fixture_error`.
- The plan pins the interpreter, dependency versions, lockfile and judge
  sources. Input, prompt, run and artifact hashes prevent accidental reuse
  across attempts. Save a summary before changing the grading environment.
  Regrade in a new plan when the environment changes.
- Summary prints JSON without executing submissions. Inspect the counts even
  on exit 0, which can include pending runs and reviews. Exit 1 signals a
  failed, invalid or missing submission or infrastructure problem. Exit 2
  signals a command or configuration error.

## Inspect a private evaluation dashboard

From the repository root, build a local HTML snapshot after recording,
judging or reviewing agent submissions.

```bash
dev-run light -- .venv/bin/python reports/dashboard.py "$batch"
```

Open `dashboard.html` inside the batch directory. Filter by family, sort
attempts or select a row for review notes, replay checks and local evidence
links. Rebuild to refresh. The generator reads the validated suite summary
and does not execute submissions. It rejects fixture batches. The snapshot
includes private review text and must stay outside public Git and CI.

The default chart shows recorded agent durations. For a timeline, save T3's
timezone-aware `startedAt` and `completedAt` in an optional `telemetry.json`
next to each `run.json`. Include the case ID as `key`, the same `thread`
link and `executedModel`. The chart uses concurrent intervals only when all
recorded durations have matching metadata. Timing metadata is supplemental
and has no effect on grades. A timeline span includes gaps between launches.

## Scientific checks and review

**Dilution.** The [default input](tasks/dilution/cases/01.json) uses a
0.12 m³ chamber and 0.0005 m³ represented sample. The independent reference uses
`C(t) = C(0) exp(−Σ Qᵢ Δtᵢ / V_chamber)`. Concentrations must agree within
1e-6 relative error. Survivor mass must agree within 1e-10 relative to both
the input and first reported value. The observer checks each native call,
interval, coefficient, sample volume and state before and after the update.
Its in-process trace cannot prevent deliberate manipulation.

**Lognormal mixtures.** The reference evaluates full-range moments in log
space for each mode and for their sum. Each value must agree within 1e-6
relative error. Check that integrating the plotted curves over log10 diameter
gives the reported totals. The replay uses a different mode count.

**Mechanism inference.** The judge enumerates compatible process subsets
under the task's exact multiplicative model. It also checks the claimed
strength of evidence and whether a physical kernel is identifiable. The
replay changes which measurements are available. Particula is optional for
this task and for lognormal mixtures.

**Review.** Check the original and replay plots against the data, units and
task-specific criteria. Read the explanation for correct assumptions,
quantitative reasoning and limits. Review intervention evidence separately.
Record the reviewer type and any lack of blinding in the notes. For example,
after verifying a dilution result with incomplete intervention evidence, use

```bash
dev-run light -- .venv/bin/python -m aeroagentbench review "$root/judgment" \
  --figure pass --interpretation pass --intervention unknown \
  --notes "Coordinator review. The plotted series match the tables. The explanation distinguishes loss of particles from loss of mass per survivor."
```

For a batch, use the run's `judgment/` directory. An automated failure cannot
be overridden. A failed expert criterion fails scientific review. A scientific
pass counts as unassisted only with evidence of no intervention
(`--intervention no`). A hint, correction or manual fix counts as `yes`.
Incomplete evidence leaves this outcome null. The original report and separate
`review.json` are retained.

## Extend the suite

Add a distinct JSON input to an existing family's `cases/` folder with a new
numeric filename and a test of its expected behavior. The CLI discovers cases
automatically. Keep a complementary replay and exercise
`suite smoke --case ID`. For a new family, register a judge in
[aeroagentbench/catalog.py](aeroagentbench/catalog.py), supply the prompt,
cases, replay and test fixture, and define its result comparison and review
criteria. Add known failures alongside a working submission.
