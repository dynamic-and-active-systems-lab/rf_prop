# Antenna test data

`half_wave_dipole_5deg.csv` is the ideal lossless half-wave dipole of
`uavrt_sim.models.antenna.half_wave_dipole` (Balanis, Antenna Theory: Analysis and Design, 4th
ed., Wiley 2016, section 4.6), tabulated on a 5-degree grid in theta and phi in the antenna
pattern CSV format of `docs/INTERFACES.md` section 7. Task w1-4 generated it on 2026-12-06 from
that function, gains rounded to six decimals. It is not measured or published data, so it has no
license beyond the repository's own.

It serves two purposes: an example of the file format for whoever writes the NEC patterns later,
and a fixed file that `tests/test_antenna.py` loads and compares with the formula, so a change to
either the loader or the formula shows up.

The two axis nulls (theta 0 and 180) are exact zeros and are written as `-inf`. A NEC table holds
a finite value there instead (a large negative number); the loader accepts either.
