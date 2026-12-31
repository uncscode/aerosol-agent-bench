# Activation thresholds in externally mixed aerosol

Work only in {directory}. Finish your T3 response within 600 s of
session start, including tools. No web, shared skills, other attempts,
repository browsing, delegation or installs. Use one CPU worker. You may
inspect installed libraries and their documentation in {peers} and the
designated venv. Do not inspect the monitoring runner. Use it for all
Python commands, including probe.py and the final solution, for example

    cd {directory}
    dev-run light -- {python} -I {runner} solution.py

{condition}

Read case.json. Write solution.py (no arguments, current-directory relative
paths), results.json and report.md. Your solution must reproduce the results
from scratch, and handle fresh data in 60 s per packet. Preserve inputs.

Each study has three externally mixed populations of spherical particles,
each at a single dry diameter (dry_m in m) with a constant positive
hygroscopicity κ and a known number concentration (number_m3 in m⁻³).
Find the exact maximum of the finite-dry-volume κ-Köhler equilibrium curve
for each bin. Include both the Kelvin term and water activity. Use the
specified constants with constant surface tension. Equivalent conventions
giving the same Kelvin length are acceptable.

Use SI throughout. Every supersaturation is the dimensionless fractional
excess S − 1, where S is the saturation ratio over flat water. For each
value in ambient_supersaturation, sum the number concentrations eligible
for equilibrium activation (ambient at or above critical). Preserve input
order and full precision. No parcel dynamics or kinetic corrections.

Return one JSON object keyed by the six study IDs 01 through 06. Each value
must be an object with arrays "critical_supersaturation" and "wet_m"
(critical wet diameter in m) in bin order, and "eligible_m3" (m⁻³) in
ambient order. In one concise section per study in report.md
explain the activation ordering quantitatively using both size and κ, compare
with an explicit alternative or approximation, describe a numerical accuracy
check with evidence, and distinguish eligibility from realized activation
with a discriminating physical measurement. Give units.

Common credit covers thresholds, diameters and counts (4), the mean of two
anonymous reasoning reviews (2), reproducibility (1), and speed on correct
reproducible studies only (1). Diameters and supersaturations have a relative
tolerance of 0.001. Counts must match exactly. Over 600 s scores zero.
Assigned packages also have up to 2 separate native-use points for
replay-verified critical values. Use direct non-JIT Python calls so return
values can be observed.
