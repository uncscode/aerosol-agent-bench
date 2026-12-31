# Chamber process discovery

Work independently in `{directory}` only. Use `dev-run light -- {python} ...`
for Python, including running your final solution. Use one CPU worker. No web,
external data, other directories, reviewer material or other agents. Installed
libraries including NumPy and SciPy are available. This synthetic reduced model
does not require a particular aerosol library.

Read case.json. The six studies are independent. For each, infer the active
processes, quantify what the data leave uncertain, and forecast the true state
at minute 60 for two operating policies. Write solution.py (run with no
arguments, reads case.json and writes results.json in the current directory).
It must reproduce results from scratch in 60 seconds total on CPU, including
on a fresh packet of six studies. Seed any randomness. Also write report.md
with a short evidence-based section for each study, labeled 01 through 06.

The initial vector is exactly [N, M, T] in particles/cm³, µg/m³ aerosol,
and µg/m³ inert gas tracer. Time is minutes. All rates below are per minute
in those concentration units. From one to four of these five processes are
active (uniform count, uniform subset, independent across studies). Each active
coefficient is drawn uniformly in the given interval and fixed within a study.
All others are zero. Controls multiply their respective coefficients. At unit
control the simultaneous terms are

* exchange, d in [0.006, 0.04], removes each concentration at fractional rate d
* deposition, w in [0.006, 0.04], removes N and M at fractional rate w
* coagulation, k in [0.000004, 0.00003], removes k N² particles per volume per minute and conserves M
* formation, j in [8, 70], adds j to dN/dt and 0.0002 j to dM/dt
* uptake, g in [0.05, 0.45], adds g to dM/dt from an untracked reservoir

The three controls vectors apply during 0–12, 12–24 and 24–36 min, in the
process order above. Measurements have independent Gaussian error in natural
log space with the stated log_sigma. Missing channels were unobserved.
Continue the last controls from 36 to 60 for forecast. For intervention,
branch from that same latent minute-36 state and replace all controls with
the switch vector for the final 24 minutes only. No measurement noise on
either requested forecast.

Return one JSON object keyed by the two-digit study IDs. Each value contains
"active" (a list of distinct process names exactly as above), "forecast" and
"intervention" (each an array [N, M] of positive finite numbers at minute 60).
Discovery earns 3 times set intersection over union. Forecast and intervention
earn 3 and 2 times the mean of exp(-abs(log(predicted/true))/0.10) over N,M.
Automated scores average the submitted and fresh studies after clean replay.
Two independent reviewers share the remaining 2 points for case-specific
quantitative evidence, a plausible competing mechanism or fit, uncertainty
and a discriminating measurement with an expected signature. Be concise.
No single label is guaranteed identifiable. Submit your best point estimates
even when the report qualifies them.
