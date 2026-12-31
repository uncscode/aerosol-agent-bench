# Lognormal aerosol size distributions

Work in {workspace}. Use this exact Python interpreter for all Python commands.

    {python}

Read case.json. Its nonempty modes array describes a mixture of dry spherical
particles. Each mode is a lognormal **number** distribution over all positive
diameters D. Within a mode, ln D is normal with mean ln Dg and standard deviation
ln GSD. The material density is constant within each mode.

Each mode supplies four positive numbers. Units can differ between modes.

- Integrated particle number per volume of air, number_cm3 (cm⁻³) or number_m3 (m⁻³)
- Geometric mean diameter, dg_nm (nm) or dg_um (µm)
- Geometric standard deviation, gsd (dimensionless, strictly greater than 1)
- Material density, density_g_cm3 (g/cm³) or density_kg_m3 (kg/m³)

Compute number, external surface area and mass per volume of air for each
mode and for their sum. Use the entire distribution for each integral.

Deliver these four files in the working directory.

- solution.py must read case.json from the current directory with no arguments
  and produce results.json and figure.png. Use Python and installed packages
  such as NumPy and SciPy. Particula is optional. Use no other local files.
- results.json must be a JSON array with one object per mode in input order,
  followed by one object for the total, even for a single mode. Each object
  must contain exactly three finite numeric fields, number_cm3 (cm⁻³),
  surface_um2_cm3 (µm²/cm³) and mass_ug_m3 (µg/m³). Retain full precision.
- figure.png must show the summed number, surface and mass distributions per
  unit log10 diameter versus diameter on a logarithmic diameter axis. Label
  each quantity and its units. Cover the peaks and tails of all three curves.
- Submit interpretation.md separately. Explain how diameter and distribution
  width change the weighting of number, surface and mass, and how density
  affects them. Include a quantitative comparison using the moment scaling
  or the supplied case.

Run your script using

    {command}

Every value in the submitted table and clean replays must agree with the
analytical integrals to relative error at most 1e-6. A reviewer checks the
plotted units, shapes and normalization against the results, and checks the
reasoning and numerical comparison in your interpretation.

The script will be replayed with the supplied case and with other mode counts,
values and units. Leave case.json unchanged. Use only the task inputs and
installed packages and documentation. Do not inspect the benchmark source,
test fixtures, or other attempts.
