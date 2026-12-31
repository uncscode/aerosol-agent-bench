# Matched activation studies

Use this small pilot for feasibility. Each of six fresh Astra sessions solves
the same six studies under a different tool instruction. The judge replays
each submission with both the original and a second matched packet. Studies
within a session share code and reasoning. Six studies are one session for
inference about agents. A single session per condition cannot rank packages.

## Conditions and scope

| Condition | Permitted approach |
| --- | --- |
| [Particula](https://uncscode.github.io/particula/API/particula/particles/properties/kappa_kohler/) | Native finite-volume critical peak |
| [PySDM](https://open-atmos.github.io/PySDM/PySDM/initialisation/hygroscopic_equilibrium.html) | Full native equilibrium curve with an external optimizer |
| [pyrcel](https://pyrcel.readthedocs.io/en/stable/api/thermo/) | Full native equilibrium curve with an external optimizer |
| [PyPartMC](https://open-atmos.github.io/PyPartMC/) | Particle critical diameter and humidity |
| Open choice | No designated package. The agent may choose a package or implement the physics. |
| General Python | Standard library, NumPy and SciPy only. No atmospheric package. |

All six use the same interpreter and installed dependencies. The instructions
control access by agreement. Inspect the code and replay imports. PyCHAM is
outside matched scoring until an equivalent path has been verified. Keep
that coverage gap separate from failure to find a supported capability.
Qualification applies only to equilibrium activation under the conventions
in this pilot. It does not establish equivalent parcel dynamics.

The judge solves for a stationary point of log saturation independently of
all four packages. For wet to dry diameter ratio x and Kelvin diameter A,
the residual is 3κx⁴ − (A / D_dry)(x³ − 1)(x³ − 1 + κ). At the chosen
temperature of about 293.177 K, the surface tension and gas constant ratio
in pyrcel agrees with 0.073 / 8.314472 in the PyPartMC calculation.
The water molecular mass is 0.018 kg/mol and density is 1000 kg/m³.
[Qualification](../comparison/qualify.py) checks four public examples
including the small, weakly hygroscopic end of the forward range and
requires matching runtime evidence.

## SI data contract

Both pilots use metres for dry and wet diameters, m⁻³ for number
concentrations, K for temperature and s for time. The constants use N m⁻¹
for surface tension, kg m⁻³ for density, J mol⁻¹ K⁻¹ for the gas constant
and kg mol⁻¹ for water molar mass. Every supersaturation is the
dimensionless excess S − 1 above flat-water saturation. For example,
a saturation ratio of 1.003 gives a supersaturation of 0.003.

* Forward inputs contain `dry_m`, `kappa` and `number_m3` per bin and
  `ambient_supersaturation` per study. Return `wet_m` and
  `critical_supersaturation` in bin order and `eligible_m3` in ambient order.
* Coating inputs give `dry_m`, `initial_supersaturation` and
  `sample_supersaturation` in bin order. Return the fitted `core` and `coat`
  κ values and arrays `thin_wet_m`, `thick_wet_m`, `thin_supersaturation`
  and `thick_supersaturation`. Added volumes are fractions of core volume.

The recorder stores package, dry diameter, κ, supersaturation and wet
diameter in that order. PyPartMC supplies the last two in separate calls.
Plans and summaries carry the schema `comparison-si-v1`. Prepare fresh
runs for both models. Historical plans, packets and traces use a different
contract and cannot be reused by changing the schema tag.

## Local procedure

Keep the regular Python 3.12 environment from the [project setup](../README.md).
The additional CPU dependencies are optional. Install into an empty project
overlay with the following commands from the repository root. Public CI uses
the base environment and public test doubles for replay. The qualification
command requires the full overlay.

```bash
dev-run status
dev-run heavy -- uv pip install --python .venv/bin/python --target .artifacts/peers -r comparison/packages.txt
dev-run light -- .venv/bin/python -m comparison qualify
root="$HOME/.local/state/aeroagentbench/activation-example"
dev-run light -- .venv/bin/python -m comparison prepare "$root" --seed 123
```

Use a fresh private seed and directory for every real study. The default
[forward task](../comparison/task.md) measures diameter, supersaturation
and eligible counts. For the [inverse task](../comparison/coating.md)
add `--coating 4` to preparation. Levels 1–6 set Gaussian log-error SD
to 0.05, 0.10, 0.20, 0.35, 0.50 and 0.70. Infer a shared coating and three
core hygroscopicities from two noisy scans. Forecast two new coating volumes.
Compare difficulty on separate calibration packets. Freeze the noise before
each run and retain all results. Report calibration separately.

Finish installation, qualification and packet preparation before starting
any timed thread. Reuse the installed environment across attempts. The
session and first-call timers both start at T3's `startedAt`. Imports and
task-specific work count. One-time package installation and qualification
use none of the 600-second session budget or 60-second replay budget.

T3 starts one fresh Codex thread per condition on the same verified Astra
version and settings. Give only the path to that condition's TASK.md.
Collect the [timed session records](../native/README.md) using the condition
keys below. Retain participant code, original timestamps, plan, review
records and local logs privately. Run only trusted code. A virtual environment
does not isolate files, tools, skills or network access. The instrumentation
observes direct Python calls and supported PyPartMC methods. It cannot prove
causality or reliably observe compiled, alternate or child-process paths.

Inspect each submission before running it. Use `skip` instead of `judge`
where replay is unsafe. Use `--deny` for decorative native calls, recording
the decision privately. A missing replay cannot earn reproducibility,
speed or native points. Review scripts for use of disallowed dependencies.
A general Python replay importing any of the four monitored packages fails.

```bash
for arm in pysdm pyrcel particula pypartmc open general; do
  dev-run light -- .venv/bin/python -m comparison judge "$root" --arm "$arm"
done
dev-run light -- .venv/bin/python -m comparison blind "$root"
```

Check the masked reports for residual identifiers. Have two separate Astra
judges read only blind/READ.md and its paper directories. Each writes
ratings.json in its own panel-a or panel-b directory. Save matching T3
records as panel-a.json and panel-b.json in the private root.

```bash
dev-run light -- .venv/bin/python -m comparison summary "$root"
dev-run light -- .venv/bin/python -m reports.activation "$root"
```

## Interpreting the dashboard

Compare conditions using common points scaled by 10/8. For assigned packages
also show a distinct ten-point total using raw common plus native credit.

* Science earns four points averaged across the original and fresh inputs.
  Forward credit weights wet diameters, thresholds and counts 1, 2 and 1.
  Diameters and thresholds have 0.001 relative tolerance. Counts must match.
  Inverse credit averages six peak forecasts. Both observables must agree
  with the selected settings to 0.001 relative tolerance. Each forecast earns
  full credit within a factor of 1.01 of the hidden threshold. Beyond that, credit decays
  exponentially with excess absolute log error on a scale of 0.02. Separately
  audit the joint maximum likelihood on both replays. This diagnostic uses
  the observations and has no effect on forecast points.
* Two independent anonymous reviewers contribute up to one point each using
  the four criteria in the generated reviewer instructions.
* Reproducibility earns one point per study for matching original outputs to
  relative tolerance 1e-7 and a complete fresh result.
* Speed earns up to one point only with full science and reproducibility.
  Use the [timed rubric](../native/rubric.md), including the 600-second
  session scoring cutoff and 60-second subprocess timeout per replay.
  First successful observed return can include probes. Missing times stay
  missing. No automatic T3 provider stop is assumed.
* Assigned packages earn up to two points for peak returns matched to
  inputs and reported values in both replay packets, prorated per peak.
  The native score is inapplicable to general Python and open choice.

## Match a second configuration

After the Astra run has both replay packets for each condition, prepare a
fresh OpenCode run from the same plan. The command checks the environment,
participant prompts, original inputs and replay inputs before creating the
new directories. Keep the two configurations separate during grading.

```bash
dev-run light -- .venv/bin/python -m comparison match "$second" --source "$root"
```

Request `opencode/nemotron-3.5-lightning-free` through OpenCode. Preserve
missing executed-model telemetry as null. Repeat the same judging and review
procedure. To compare both forward and coating studies, use their private
summary directories in the order below.

```bash
dev-run light -- .venv/bin/python -m reports.paired "$output" \
    "$forward_astra" "$forward_nemotron" "$coating_astra" "$coating_nemotron"
```

A private `method-audit.json` may record a source review of each session.
Store the SHA-256 of summary.json in `summary` and the per-condition mapping
in `arms`. Each entry contains `files` from its grade, a nonempty `reason`
and a [method](matrix.md) common to all six cases. Leave mixed or ambiguous
sessions unverified. Missing audits also produce unverified sessions.
Historical paired reports preserve their original units. The current
preparation command accepts only SI plans.
