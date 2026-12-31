# Timed Particula chamber studies

Read the [participant brief](task.md) and [scoring protocol](rubric.md).
This is a separate instrument from the [synthetic challenge](../studies/README.md).
Scores across versions measure different things. Each script fits six blinded
chambers and predicts two futures. A comparison uses four paired blocks per
configuration with one fresh replay packet per block.

Known transport properties leave the agent to infer two common loss settings
from noisy, size-resolved number densities. Particula 0.6.0 supports the
neutral spherical wall coefficient from eddy diffusivity, particle diffusivity,
settling velocity and chamber radius, and the exact finite-step dilution
operator. The reference computes the order-one Debye integral using independent
adaptive quadrature and integrates the linear losses analytically. Unit tests
check agreement across the available eddy settings. Multiple hypotheses can
explain a noisy endpoint. Judge uncertainty separately from recovery of
the generating values.

Cases, Particula calls, results and reports use SI throughout. Divide the
volumetric flow in m³/s by the spherical chamber volume in m³ to obtain
the ventilation coefficient in s⁻¹. Both loss processes act on number
densities in m⁻³. The switch multiplies the flow by a dimensionless factor.
Prepare fresh packets for this schema. The session plan records the protocol
version, so grade earlier packets with the revision that prepared them.

## Operator procedure

Use the project's Python 3.12 environment. Run the following from the repository
root. The example seed is public. Use new private seeds for real experiments and
keep all working directories, results, telemetry and review records outside Git.

```bash
root="$HOME/.local/state/aeroagentbench/native-example"
dev-run light -- .venv/bin/python -m native "$root" prepare calibration 7 123
```

Choose a fresh directory and use `evaluation` for the matched comparison.
Levels 1 through 7 increase natural-log measurement SD from 0.005 to 0.7.
Keep paired assignments unchanged. Use one new T3 thread per plan entry and
give it the absolute TASK.md path only. Confirm target availability first.
Use the pinned Codex and free OpenCode targets, with no fallback. T3 manages
the threads. Collect the same sidecar records as for the synthetic challenge,
including the T3 timestamps `startedAt` and `completedAt` with UTC offsets,
in `$root/<id>.json`. Use nulls for unavailable telemetry. The grader derives
elapsed time from the timestamps. Never substitute a script runtime.

Inspect submissions before trusted local replay. The observer runs within the
participant process. It records the first successful monitored process call,
which can be a probe. Matching numerical arguments and returns on replay
provide evidence of use. Inspect the source for decorative calls, manually
implemented substitutes and unmonitored activity. Use `--deny wall` and/or
`--deny dilution` on a single submission as appropriate. Keep the decision
and reason locally. Use `skip` in place of `judge` where rerunning a script
would be unsafe or change the submission, including hardcoded output paths.
The virtual environment and reviewer masking do not enforce isolation.

```bash
dev-run light -- .venv/bin/python -m native "$root" judge astra-1 astra-2
dev-run light -- .venv/bin/python -m native "$root" blind
```

Inspect anonymous packets for identifying text. Two fresh Astra reviewers
receive only `blind/READ.md` and the adjacent papers. Each writes its own
`panel-a/ratings.json` or `panel-b/ratings.json`. Capture reviewer telemetry
as `panel-a.json` and `panel-b.json` in the experiment root. Reviewers share
a model family and their judgments may be correlated.

```bash
dev-run light -- .venv/bin/python -m native "$root" summary "Calibration 1"
dev-run light -- .venv/bin/python -m reports.native "$root/dashboard.html" "$root/summary.json"
```

Pass all calibration summaries and the frozen evaluation summary to the last
command to display them together. Group by session when interpreting variation.
Differences between configurations may reflect harness, routing and tools.
