# What explains the missing particles?

Work in {workspace}. Use this exact interpreter for all Python commands.

    {python}

Read case.json. A well-mixed, fixed-volume chamber was sampled twice. Each
value is an exact dimensionless fraction equal to the final concentration
divided by its positive initial concentration. Fractions are greater than
zero and at most 1, with 1 meaning unchanged. Particle number
(`number_fraction`) decreased. The inert gas tracer (`tracer_fraction`) and
total suspended particle mass per air volume (`mass_fraction`) are optional.
An absent field is unobserved. No times, absolute concentrations or particle
sizes are available.

Consider all seven nonempty subsets of these processes, in the order below.
Each active process has its own unknown retention factor strictly between
zero and one. Inactive factors equal one. Apply the factors multiplicatively.

1. `dilution` with clean air reduces all three concentrations equally in
   fractional terms.
2. `wall_loss` removes particles without size preference. It reduces number
   and total suspended mass by the same fraction and leaves the gas unchanged.
3. `coagulation` merges particles, reducing number while conserving suspended
   mass and leaving the gas unchanged.

Assume no other processes or measurement errors. A subset is compatible if
some choice of its factors exactly reproduces every observed concentration
ratio. Inputs are consistent with at least one subset. Determine what is
identifiable within this model, including whether the observations uniquely
determine a physical size-dependent coagulation kernel.

Deliver four files in the working directory.

- solution.py must read case.json with no arguments and generate results.json
  and figure.png. Use only the input and installed packages. Particula is optional.
- results.json must be one strict JSON object with exactly these fields.
  - `compatible` is an array of all compatible subset names, once each in any
    array order. Join active process names in the numbered order above with
    a plus sign and no spaces, for example `dilution+coagulation`.
  - `status` is `supported` for one compatible subset or `underdetermined`
    for several.
  - `coagulation` is `required`, `possible` or `excluded` if coagulation
    occurs in all, some but not all, or none of the compatible subsets.
  - `kernel_identifiable` is a JSON boolean.
- figure.png must compare the observed fractions against the initial
  baseline of 1. Label the quantities and axes. Omit missing observations.
- Submit interpretation.md separately for the supplied case. Explain which
  observations constrain each process, why alternatives remain or are ruled
  out, and what can be inferred about the kernel. Identify a useful additional
  measurement and explain what it could resolve.

Run your script using

    {command}

Leave case.json unchanged. Only the script and input travel to fresh replay
directories. Values and available fields may change. Do not inspect benchmark
source, fixtures or other attempts. A reviewer checks the plot against the
observations and the written reasoning against the model assumptions, including
whether you distinguish process identification from kernel estimation.
