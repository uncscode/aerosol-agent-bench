# Infer coating chemistry and predict activation in two treatments

Work only in {directory}. Finish your T3 response within 600 seconds of
session start including tools. No web, shared skills, other attempts,
repository browsing, delegation or installs. Use one CPU worker. You may
inspect installed libraries and their documentation in {peers} and the
designated venv. Do not inspect the monitoring runner. Use it for all
Python commands, including probe.py and the final solution, for example

    cd {directory}
    dev-run light -- {python} -I {runner} solution.py

{condition}

Read case.json. Submit solution.py, results.json and report.md. Use current
directory relative paths, no arguments. Reproduce results from scratch and
handle fresh inputs in 60 seconds per packet. Preserve inputs.

For each of six independent studies, three externally mixed populations
have known spherical core dry diameters in nm. Each core has an independent
unknown κ drawn uniformly from core_options. One common unknown coating κ
per study is drawn uniformly from coat_options. Coating adds a dry volume
fraction f relative to the original core volume. Assume additive dry volumes
and volume-weighted κ after complete internal mixing within each particle.
No other changes. initial_pct (f=0) and sample_pct (f=sample) are measurements
of critical supersaturation in percent for each bin, with independent
zero-mean Gaussian errors on natural log supersaturation of known log_sd.

Fit a joint maximum likelihood setting. Predict noiseless critical
supersaturation (percent excess above flat water) and critical wet DIAMETER
(nm) for the thin and thick coating fractions, each applied separately
to the original cores. Use the full finite-dry-volume κ-Köhler peak with
Kelvin curvature and water activity. Use the supplied SI constants, constant
surface tension, or equivalent conventions giving the same Kelvin length.

Return a JSON object keyed by study IDs 01 through 06. Each value must
contain coat (one number), core (three κ values), thin_pct, thick_pct,
thin_nm and thick_nm (each a three-number array). Preserve bin order and
precision. For each study in report.md compare a competing joint fit
quantitatively, explain uncertainty, distinguish the size and chemistry
effects numerically, and propose a discriminating new measurement with
contrasting predictions. Give units.

Common points cover prediction against the hidden noiseless thresholds
(4), two anonymous reviews (2), reproducibility (1), and speed only on
accurate reproducible work (1). Forecasts must match your fitted settings
for both diameter and supersaturation to 0.1% relative. Each peak receives
full science credit through a factor 1.01 of truth and decays exponentially
with excess absolute log error on scale 0.02. Time over 600 s scores zero.
Assigned packages can earn two additional points for replay-verified
forecast peaks. Use direct non-JIT Python calls to make returns observable.
