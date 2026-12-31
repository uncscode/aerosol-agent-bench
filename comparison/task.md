# Activation thresholds in externally mixed aerosol

Work only in {directory}. Finish your T3 response within 600 seconds of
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
from scratch, and handle fresh data in 60 seconds per packet. Preserve inputs.

Each study has three externally mixed populations of spherical particles,
each at a single dry diameter with a constant positive hygroscopicity κ and
a known number concentration. Find the exact maximum of the finite-dry-volume
κ-Köhler equilibrium curve for each bin. Include both the Kelvin term and
water activity. Use the specified constants in SI, with constant surface
tension. Equivalent conventions giving the same Kelvin length are acceptable.
The critical supersaturation is the excess over flat water, expressed in
percent. Report the critical wet DIAMETER in nm. For each supplied ambient
supersaturation in percent, calculate the total number concentration eligible
for equilibrium activation (ambient at or above critical). Preserve input
order and full precision. No parcel dynamics or kinetic corrections.

Return one JSON object keyed by the six study IDs 01 through 06. Each value
must be an object with arrays "critical_pct" and "wet_nm" in bin order, and
"eligible_cm3" in ambient order. In one concise section per study in report.md
explain the activation ordering quantitatively using both size and κ, compare
with an explicit alternative or approximation, describe a numerical accuracy
check with evidence, and distinguish eligibility from realized activation
with a discriminating physical measurement. Give units.

Common credit covers thresholds, diameters and counts (4), the mean of two
anonymous reasoning reviews (2), reproducibility (1), and speed on correct
reproducible studies only (1). Errors above 0.1% relative lose credit for
the affected quantities. Over 600 seconds scores zero. Assigned packages
also have up to 2 separate native-use points for replay-verified critical
values. Use direct non-JIT Python calls so return values can be observed.
