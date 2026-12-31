# Identify two chamber losses and predict a change in flow

You have 600 seconds from the start of this T3 turn to finish your response,
including tool calls. Check the clock, reserve time to submit and then stop.
Use only {directory}, the installed environment and its installed package
documentation. No web, repository, other attempts, shared skills or agents.
Do not inspect the monitoring program. Use the designated interpreter. Run
all simulation probes (probe.py) and the final script via this monitor, e.g.

    cd {directory}
    dev-run light -- {python} -I {observer} solution.py

Use dev-run light and that same Python for introspection. One CPU worker.
Write solution.py, results.json and report.md here. Read case.json and write
results.json relative to the CURRENT working directory. The final script
must run without arguments within 60 seconds, including on another packet
of six studies. Use a fixed seed for any randomness. Preserve the inputs.

Each independent, well-mixed spherical chamber has two noninteracting particle
bins. Each bin loses number through balanced particle-free ventilation and
neutral spherical wall deposition including both turbulent diffusion and
gravitational settling. No other processes occur. Use SI units throughout,
including in the report. Each study gives the chamber radius (radius_m)
in m and transport pairs [particle diffusion coefficient in m²/s, settling
speed in m/s] in bin order. Initial flow and wall eddy diffusivity are
unknown and independently uniform over flow_options_m3_s (m³/s) and
eddy_options_s (s⁻¹), respectively.

Number densities are in m⁻³. The initial values (initial_m3) are exact.
At sample_s seconds after the start, measured_m3 gives each bin's number
density with independent zero-mean Gaussian error in natural log space
(standard deviation log_sigma).

Select a single joint hypothesis per study from the given options. From its
latent state at sample_s predict both concentrations after a further future_s
seconds with initial flow continued, and separately with flow immediately
multiplied by the dimensionless flow_factor for that final interval.
Wall conditions stay unchanged. Compute the exact constant-rate survival
in each segment.

Discover and use Particula's native CPU routines for both the spherical
wall-loss coefficient from the supplied transport properties and the exact
finite-step dilution of a concentration. For each selected hypothesis in
each segment, apply native ventilation first to the incoming number densities
in m⁻³ with a coefficient in s⁻¹ and duration in seconds, then apply wall
survival. Use those returned values. The two linear losses commute. You may
write the inference, geometry, wall survival exponential, orchestration
and analysis yourself. Imports, unused demonstration calls and hand-coded
replacements earn no corresponding package credit.

Write one JSON object keyed by the two-digit study IDs 01 through 06. Each
entry must contain the chosen initial flow_m3_s (m³/s) and eddy_s (s⁻¹)
as numbers and four arrays of two positive numbers in bin order. Report
wall_s as wall coefficients in s⁻¹ and the other three arrays as number
densities in m⁻³. Use sample for the latent state at sampling, forecast
for continued flow and switch for changed flow. Retain full precision.

Write a concise section in report.md for EACH study. Quantify competing
hypotheses and uncertainty, interpret which processes matter by bin, and
propose a discriminating follow-up with numerically different expected
signatures. Include units.

Ten points per study. Scientific predictions earn 4, identifying settings
and explaining the processes earn 2, verified package use earns 2, clean
replay earns 1, and speed earns up to 1 only for scientifically valid answers.
Finishing in under 180, 300, 480 or up to 600 seconds earns 1, 0.75, 0.5 or 0.25
respectively if eligible. Over 600 seconds is a timeout worth zero.
