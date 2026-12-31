# Process discovery

This challenge tests inverse modeling under limited observations. The
[assignment](task.md) specifies the forward model and priors. Agents choose
among 30 nonempty subsets of up to four processes, fit uncertain rates,
forecast number and mass, and predict an intervention. They must defend a
choice and propose a measurement that would distinguish plausible alternatives.
The reduced equations are synthetic. A result here says nothing about native
Particula execution, real chamber validation or the effect of Helper.

## SI inputs and predictions

Each study starts with an exact `[N, M, T]` vector. Particle number N is
in m⁻³. Aerosol mass M and tracer mass T are concentrations in kg m⁻³.
The three dimensionless control vectors each apply for 720 s. Measurements
record elapsed `time_s` and the available channels, rounded after noise to
0.1 m⁻³ for N and 1e-16 kg m⁻³ for M and T. Both predictions use the
latent state at 2160 s and return `[N, M]` at 3600 s in the same SI units.
The assignment gives the SI coefficient bounds and mass per formed particle.
Generate fresh plans for this format. Earlier plans have different input
and grader hashes.

## Experimental unit and calibration

A T3 attempt fits six unrelated studies with one program. Each study also has
a fresh replay counterpart. A paired evaluation schedules four attempts per
model for 24 displayed studies per model. Within a block, models receive the
same measurements and replay inputs. Compare paired blocks. The six scores
in a block share a program and the two replays share a submission.

Use fresh seeds outside Git. Keep calibration separate. Start with level 4,
use two fresh Astra attempts per calibration round and target an inclusive
mean of 4.5 to 5.5. Increase the level above the target and decrease it below.
Take two steps if the mean is more than 1.5 points from 5, otherwise take
one. On reaching the band freeze the instrument, then use fresh evaluation
blocks. Report every round, including out-of-band evaluations. Never change
points, drop difficult studies or mix calibration with the evaluation mean.
A miss on new blocks can motivate another explicitly labeled experiment.
If levels bracket the band or reach the end of the scale, report the mismatch
and refine the measurement design. Level 6.5 is the intermediate design for
levels 6 and 7. Do not reroll until a favorable mean appears.

| Level | Samples in 2160 s | Log standard deviation | Channels |
| --- | ---: | ---: | --- |
| 1 | 12 | 0.001 | Number, mass, tracer |
| 2 | 9 | 0.01 | Number, mass, tracer |
| 3 | 6 | 0.035 | Number, mass, tracer |
| 4 | 4 | 0.08 | Number, mass, tracer |
| 5 | 3 | 0.12 | Number, mass |
| 6 | 2 | 0.18 | Number, mass |
| 6.5 | 1 | 0.21 | Number, mass |
| 7 | 1 | 0.25 | Number |

Information loss can make even an optimal estimator uncertain. Hidden
generating labels and concentrations evaluate prediction under the stated
prior. They do not establish that a unique solution exists. A mean of 5/10
describes average partial credit. Report pass rates separately.

## Running locally

Use the locked interpreter and an unused private directory **outside the
checkout**. The commands below illustrate the workflow with a public example
seed. Never reuse that seed for a withheld evaluation.

```bash
root="$HOME/.local/state/aeroagentbench/example"
dev-run light -- .venv/bin/python -m studies "$root" calibration 4 123
```

For a comparison replace `calibration` with `evaluation`, choose the calibrated
level and use an independent seed and directory. The CLI prepares the files.
The operator starts one fresh T3 thread per entry in the private plan, confirms
provider availability and passes only the corresponding TASK.md path. Use
Codex for Astra and the explicit free Nemotron target on OpenCode. No automatic
fallback. Record requested settings and differences in actual tool access.
A cross-harness comparison describes two configurations together.

Keep each T3 record in `$root/<attempt-id>.json` next to its attempt folder.
Use the same format for `panel-a.json` and `panel-b.json`. Include a unique
T3 thread link in `thread`, the T3 provider instance ID in `provider`, the
requested `model`, the reported `executedModel` or null if unavailable, the
terminal `outcome` (completed, failed, interrupted or cancelled), `elapsed_s`
(number or null), and the available `options`. Verify settings and transcripts
separately. Missing executed-model telemetry leaves the route unconfirmed.

Inspect each script before executing it. Use `skip` instead of `judge` for an
absent or untrusted submission. Record all attempts. Each replay runs the
script alone with a case file and a 60 second timeout. Both replays must run,
the original must reproduce and a report must exist. Replay checks numeric
values with relative tolerance 1e-7 and zero absolute tolerance. Failures
count as zero. An invalid claim earns no credit for the affected component.

```bash
dev-run light -- .venv/bin/python -m studies.panel "$root" judge astra-1 astra-2
dev-run light -- .venv/bin/python -m studies.panel "$root" blind
```

Start two independent Astra reviewers with the same anonymous
`blind/READ.md` and its adjacent papers. Each writes only its own
`panel-a/ratings.json` or `panel-b/ratings.json`. Check the redaction before
dispatch. Reviewers receive observations and submissions without the key
or numerical scores. Their ratings share a model and may share biases.
The filesystem and network are unrestricted. Treat blinding and workspace
boundaries as instructions to trusted agents.

```bash
dev-run light -- .venv/bin/python -m studies.panel "$root" summary "Calibration 1"
dev-run light -- .venv/bin/python -m reports.discovery "$root/dashboard.html" "$root/summary.json"
```

Pass all desired summary paths in order to the dashboard. Use one evaluation
level per dashboard. Keep generated files and private inputs out of CI and Git.

## Judges

* Active process names earn up to 3 points by set intersection over union.
* Forecast and intervention earn up to 3 and 2 points. Each uses the mean
  of `exp(-abs(log(prediction/truth))/0.10)` over number and mass.
* The program averages each numerical component over the original and
  independent replay at the same study index. Two judges each award up to
  2 points on the original report. The final score adds their mean. Each
  judge awards half a point per criterion for quantitative evidence,
  a concrete competing fit, calibrated uncertainty and a measurement with
  distinguishing signatures. Disagreements remain visible.

The reference uses a shifted Riccati solution for number and exact linear
propagators for mass and tracer. Public tests compare all 32 switch
combinations with independent adaptive ODE integration.
