# Matched aerosol problems

All inputs and outputs use SI. Use m, s, kg, K, mol, concentrations per m³,
and dimensionless fractions. Pa, J, N and W denote coherent SI derived units.

Finish in 600 seconds from T3 start, including tools and your final response.
Only work in {folder}. Installed libraries and their docs are available in
{peers} and the designated venv. Do not read other files, the runner, other
attempts or repository source. No web, shared skills, installs or delegation.
One CPU worker. Use this command for probes and for your final solution.

    cd {folder}
    dev-run light -- {python} -I {runner} solution.py

{condition}

Read case.json. It maps ten independent problem IDs to title, question,
inputs and exact output names. Write solution.py defining solve(key, inputs)
where key is the two-digit string ID and inputs is the problem's inputs dict.
Return a dict of the required finite numeric scalars. The runner calls solve
once per problem and writes results.json for you. No other input or output
paths. Make the code work on fresh inputs within 60 seconds for the entire
packet. Do not hardcode results. Native functions should be called directly
from solve or its helpers so their successful returns can be recorded.

Also submit report.json, a JSON object mapping each ID to a short paragraph.
Explain the mechanism, answer any interpretation request, give quantitative
evidence and a numerical check or competing prediction with units. Identify
actual package use or limitations. Complete as many independent problems as
possible. Missing answers get zero. No extra files are required.

Every condition is graded on identical scientific targets. General Python
fallback is allowed where an assigned package lacks a capability. State
what you used. Scoring uses the mean of submitted and fresh-input numerical
accuracy (4 points, relative tolerance 1e-5, absolute floor 1e-30), reasoning
(2 points, two independent reviews), reproducibility (1) and speed for fully
correct reproducible work (1). Scale these eight points to ten. The panel
checks mechanism, quantitative interpretation, verification and limitations.
Native execution evidence is recorded separately. Over 600 s earns zero.

Separate method scores distinguish direct package results, calculations
extending package outputs, and handwritten physics. Imports and unused
calls receive no package recognition. Your report should identify which
part of your computation actually determined the result.
