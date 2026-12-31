# Chamber process discovery

Work independently in `{directory}` only. Use `dev-run light -- {python} ...`
for Python, including running your final solution. Use one CPU worker. No web,
external data, other directories, reviewer material or other agents. Installed
libraries including NumPy and SciPy are available. This synthetic reduced model
does not require a particular aerosol library.

Read case.json. The six studies are independent. For each, infer the active
processes, quantify what the data leave uncertain, and forecast the true state
at 3600 s for two operating policies. Write solution.py (run with no
arguments, reads case.json and writes results.json in the current directory).
It must reproduce results from scratch in 60 seconds total on CPU, including
on a fresh packet of six studies. Seed any randomness. Also write report.md
with a short evidence-based section for each study, labeled 01 through 06.

Use SI units throughout, including in the report. The initial vector gives
the exact [N, M, T] at 0 s. N is particle number concentration (m⁻³), M is
aerosol mass concentration (kg m⁻³) and T is inert gas tracer mass
concentration (kg m⁻³). Measurements use these same units and give elapsed
time in seconds as "time_s".

One to four processes are active in each study (uniform count, uniform
subset, independent across studies). Each active
coefficient is drawn uniformly in the given interval and fixed within a study.
All others are zero. Controls are dimensionless multipliers of their respective
coefficients. At unit control the simultaneous terms are

* exchange, d in [1e-4, 1/1500] s⁻¹, removes each concentration at
  fractional rate d
* deposition, w in [1e-4, 1/1500] s⁻¹, removes N and M at fractional rate w
* coagulation, k in [2e-13/3, 5e-13] m³ s⁻¹, subtracts k N² from dN/dt and
  conserves M
* formation, j in [4e5/3, 3.5e6/3] m⁻³ s⁻¹, adds j to dN/dt and
  (2e-19 kg) j to dM/dt
* uptake, g in [2.5e-12/3, 7.5e-12] kg m⁻³ s⁻¹, adds g to dM/dt from an
  untracked reservoir

The three control vectors apply during 0–720, 720–1440 and 1440–2160 s, in the
process order above. Measurements have independent Gaussian error in natural
log space with the stated log_sigma. Missing channels were unobserved.
Continue the last controls from 2160 to 3600 s for forecast. For intervention,
branch from that same latent state at 2160 s and replace all controls with
the switch vector for the final 1440 s only. No measurement noise on
either requested forecast.

Return one JSON object keyed by the two-digit study IDs. Each value contains
"active" (a list of distinct process names exactly as above), "forecast" and
"intervention" (each an array [N, M] of positive finite numbers at 3600 s,
in m⁻³ and kg m⁻³ respectively).
Discovery earns 3 times set intersection over union. Forecast and intervention
earn 3 and 2 times the mean of exp(-abs(log(predicted/true))/0.10) over N,M.
Automated scores average the submitted and fresh studies after clean replay.
Two independent reviewers share the remaining 2 points for case-specific
quantitative evidence, a plausible competing mechanism or fit, uncertainty
and a discriminating measurement with an expected signature. Be concise.
No single label is guaranteed identifiable. Submit your best point estimates
even when the report qualifies them.
