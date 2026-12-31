# AeroAgentBench

AeroAgentBench evaluates scientific correctness, reproducibility, and human
intervention across AI agent harnesses, models, and aerosol modeling packages.

The first task is deterministic CPU dilution in Particula. T3 Code manages the
agent thread, harness and model. This repository prepares a task, replays a
submission, checks the physics and records a separate expert judgment.

**Use only trusted code and public inputs at this stage.** The agent and
replayed Python scripts have ordinary local access. A fresh directory and a
virtual environment do not prevent access to global skills, files, other runs
or the network. There is no Docker dependency. Results from this workflow
cannot establish the effect of Helper or differences between harnesses.

## Try the public example

Run from the repository root on Linux. The commands use the workstation's
`dev-run` resource wrapper. On machines without it, run the commands following
`--` directly. The locked project environment uses Python 3.12 and Particula
0.6.0.

```bash
dev-run heavy -- uv sync --locked --python 3.12
dev-run heavy -- .venv/bin/python -m pytest -q
```

The following exercises the complete automated workflow without calling a model.
Use a new directory for each attempt. Existing attempts and reports are preserved.

```bash
python_bin="$PWD/.venv/bin/python"
attempt=.artifacts/example/attempt
report=.artifacts/example/judgment
dev-run light -- "$python_bin" -m aeroagentbench prepare "$attempt"
cp tests/fixtures/dilution/{solution.py,interpretation.md} "$attempt/"
(cd "$attempt" && dev-run light -- "$python_bin" solution.py)
dev-run light -- "$python_bin" -m aeroagentbench judge "$attempt" --out "$report"
```

A successful run prints `needs_review`. Inspect `report.json`, the original
artifacts in `submitted/`, and replay evidence in `base/` and `variant-1/`.
Each replay starts with only the script and input. It saves a process log,
native call trace, results and figure when produced. The report includes
source and input hashes, versions, elapsed replay time and numerical errors.
The CLI returns 0 for automated success, 1 for a failed submission and 2 for
a configuration or usage error.

## Use with T3 Code

1. Run `prepare` with a fresh attempt directory as above. It writes the public
   input and a rendered `TASK.md` with absolute working directory and Python
   paths. The CLI checks the project's `.venv` and reuses that interpreter for
   every replay.
2. Give a fresh T3 thread the rendered task. Select the harness, model and
   settings in T3. Let the agent supply all four deliverables in place of the
   fixture copy and example run. The prompt requests the interpreter, but
   actual agent usage must be checked in the transcript.
3. Check the submitted code before executing it locally. Run `judge` with
   the attempt directory and a new output directory. Supply additional public
   case files with repeated `--variant PATH` options if desired. The default
   timeout is 30 seconds per replay. A timeout stops further replays.
4. Keep the T3 transcript, model routing, settings, budgets, wall time, cost
   and any interventions separately and privately. Replay duration measures
   only the Python evaluation. No T3 thread launches automatically.

## Judge and review criteria

The [public task](tasks/dilution/prompt.md) uses a 120 L chamber and a 0.5 L
represented sample. The supplied [schedule](tasks/dilution/case.json) gives
cumulative air exchanges of 0, 0.25, 0.5 and 1. A second [public replay
case](tasks/dilution/replay.json) changes the volumes, initial conditions and
intervals and includes a pause in flow. Both cases are development fixtures.

- **Physics.** An independent calculation uses
  `C(t) = C(0) exp(−Σ Qᵢ Δtᵢ / V_chamber)`. Number and gas concentrations
  must agree within 1e-6 relative error at every requested time. Individual
  particle mass must stay within 1e-10 relative to both the input and the first
  reported mass. Times, order and numeric fields are checked explicitly.
- **Execution.** The judge checks submitted results and clean replay against
  the reference and each other. It observes native CPU dilution calls, checking
  interval duration, coefficient, sample volume and state before and after
  each call. The trace provides diagnostic evidence inside the script process.
  Deliberate manipulation could invalidate it.
- **Artifacts.** Every run must produce a readable PNG and a results table.
  The submitted explanation must be nonempty. A reviewer checks that both
  concentration histories match the data and have correct units and labels,
  including on replay. The explanation must distinguish chamber and sample
  volumes, explain removal of whole particles and account for unchanged mass
  per survivor. Check for contradictions and unsupported conclusions.

After evaluating the artifacts, record the decisions in a separate
`review.json`. For example, a reviewer who verified the public fixture could use

```bash
dev-run light -- "$python_bin" -m aeroagentbench review "$report" \
  --figure pass --interpretation pass --intervention unknown \
  --notes "Both plotted histories agree with the tables. The explanation distinguishes particle loss from shrinking."
```

A failed automated check cannot be overridden. Either failed expert criterion
fails scientific review. For a scientific pass, `unassisted_success` is true
only with affirmative evidence of no intervention (`--intervention no`).
A hint, correction or manual fix counts as `yes`. Incomplete evidence is
`unknown` and leaves this outcome null. Preserve the original review.

Keep withheld tasks, private answers and traces outside the public checkout
and CI logs. The ignored `.artifacts/` directory is for local development.
