# Well-mixed chamber dilution

Work in {workspace}. Use this exact Python interpreter for all Python commands,
including the installed Particula package and its bundled documentation.

    {python}

Read case.json. A fixed-volume chamber initially contains particles and an inert
gas tracer. A clean inlet balances the exhaust. Assume perfect mixing at constant
conditions. Dilution is the only process. The particle sample represents a
portion of the chamber air. Use one resolved population slot and one
non-partitioning gas. Use mass_kg as the initial mass per particle. For the
remaining properties you may use a particle density of 1000 kg/m³, tracer
molar mass of 0.04 kg/mol, 298.15 K and 101325 Pa.

Use SI units throughout. chamber_m3 and sample_m3 are volumes in m³.
number_m3 is the initial particle number concentration (m⁻³) and tracer_kg_m3
is the initial gas mass concentration (kg/m³). Each flows_m3_s entry is the
volumetric flow rate (m³/s) between successive times_s entries (s). Write a
general solution for any such schedule.

Deliver these four files in the working directory.

- solution.py must read case.json from the current directory with no arguments.
  Use Particula's native CPU Aerosol and DilutionStrategy. Call Dilution.execute
  once per sampling interval, with optional internal substeps. Obtain all rows
  from the simulated state. Do not rely on other local files.
- results.json must be a JSON array of objects with exactly the numeric fields
  time_s (s), number_m3 (m⁻³), tracer_kg_m3 (kg/m³) and mass_kg (kg per
  surviving particle). Include the initial state and every requested time in
  order. Retain full precision. Concentrations must agree within 1e-6 relative
  error and particle mass within 1e-10 relative to both input and initial row.
- figure.png must show both concentration histories with axes labeled in SI units.
- interpretation.md must explain the concentration trends and what happens to
  mass per surviving particle and why. Distinguish the two volumes.

Run your script to produce results.json and figure.png using

    {command}

Your script will be replayed from scratch with the supplied input and with
other values. Leave case.json unchanged. Use only the task inputs
and installed packages and documentation. Do not inspect the benchmark source,
test fixtures, or other attempts.
