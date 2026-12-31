# Timed native chamber protocol

A session starts at the T3 run's startedAt and finishes at completedAt.
Provider queueing before start is excluded. Thinking, setup, commands,
workstation queues and final response are included. Use unrounded seconds.
A missing interval is a timing failure. Over 600 s is a timeout and earns
zero, even if artifacts were written earlier. T3 delegation does not offer
a hard wall-clock kill here. The limit applies to scoring. A process may
finish later. Report all overruns. Replay uses a separate hard 60 s per
packet. First native time is the first successful monitored return in a
probe or solution between T3 start and finish, minus start. Missing events
stay missing. Replay events never backfill this measure.

Four sessions each contain six studies per model. Within a block use identical
cases and fresh variants across configurations. Grade both packets with the
same rules and average components per study. Count failures and timeouts in
the denominator. Missing submissions are failures. Two fresh anonymous
reviewers assess the original reports. Each awards up to one point in
quarter-point steps for quantitative bin-specific mechanism attribution,
a numerical competing fit, calibrated uncertainty and a follow-up with
contrasting quantitative predictions. Average their scores.

* Science earns up to 4, one point per bin per final policy, using
  exp(−abs(log(predicted/true))/0.10). Compare with hidden generating
  number densities in m⁻³. Wrong output shape or nonpositive values earn
  no credit.
* Discovery earns 0.5 per correct latent setting (flow_m3_s in m³/s and
  eddy_s in s⁻¹) plus the mean review point.
* Native credit earns one point per process from successful replay calls
  matching the chosen hypothesis, case inputs and returned state for both
  bins. Require the native wall coefficients and exact dilution steps over
  the sample and both future branches. Check dilution inputs and returns in
  m⁻³, rates in s⁻¹ and durations in s. Inspect source for actual use and
  deny credit for decorative calls or replacements.
* Reproducibility earns one for complete original results reproducible to
  relative 1e-7 and a successful complete fresh replay. Missing or broken
  replay receives no native or reproducibility credit. Retain scientific
  and reasoning credit from valid submitted rows, with missing fresh rows
  earning zero on the second half of numerical points.
* Efficiency requires reproducibility. All four endpoint predictions in
  both packets must have relative error at most 0.10 and be consistent
  with the selected settings and state. Award 1 for [0,180), 0.75 for
  [180,300), 0.5 for [300,480), and 0.25 for [480,600] seconds.

Keep calibration and evaluation disjoint. Pilot two Astra sessions at level
7 based on public synthetic design checks. Target a mean of 4.5 through 5.5
inclusive with all sessions scored. Adjust measurement noise only, freeze
on reaching the band, then use fresh blocks for evaluation. Report misses.
