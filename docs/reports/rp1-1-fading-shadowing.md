# Report: task rp1-1, fading and shadowing

`rf_prop/fading.py` and `Link.faded_power` now add Rician fast fading and a correlated shadowing
field to the median link, built as contract section 13 specifies ("the contract" is
`docs/INTERFACES.md`). All five checks that section asks for are made by tests in
`tests/test_fading.py`, and every one passes. The median results are unchanged: on 300 positions,
every field of `received_power`'s result is identical, bit for bit, to what `origin/main` gives.
`python -m pytest -m "not network"` passes: 575 tests in 20 s, 47 of them new (6 s).

## What I did

- **`rf_prop/fading.py`** (new). `FadingField(scenario)` reads the scenario's `fading` section,
  draws the plane waves for every transmitter at construction, and then evaluates two functions of
  position, `shadowing_db(transmitter_id, lat_deg, lon_deg)` and
  `fast_fading_db(transmitter_id, lat_deg, lon_deg, amsl_m)`, vectorized and broadcasting as the
  contract's section 4 says. Positions become meters east, north and up from the site's reference
  point through `geometry.geodetic_to_enu`. The module docstring gives the equations and their
  sources (Clarke 1968, Jakes 1974, Rice 1948, Gudmundson 1991) and the exact layout of the random
  draws.
- **The median of the fast-fading gain.** Writing the scattered part as (X + jY)/sqrt(2) with X
  and Y standard normal gives 2(K+1)G = (X + sqrt(2K))^2 + Y^2, a noncentral chi-square with 2
  degrees of freedom and noncentrality 2K. So `G_median = ncx2.median(2, 2K) / (2(K+1))`, and
  ln 2 for Rayleigh (K = 0 as a power ratio, `k_factor_db: -.inf`). It is computed once per
  `FadingField` (K is one setting for the whole scenario).
- **Random draws.** Two generators, `rng.stream(seed, "fast_fading")` and
  `rng.stream(seed, "shadowing")`, created once per field. For each transmitter in the scenario's
  order: from `fast_fading`, an N-by-2 block of uniforms for N directions (up component 2u - 1,
  azimuth 2 pi v, which is uniform on the sphere), then N phases; from `shadowing`, N uniforms for
  the lengths, N for the azimuths, N for the phases. Only `Generator.random` is used. The count
  never depends on the values (the draws are made even with `shadowing_sigma_db: 0`).
- **Settings.** Unknown keys are rejected always. `enabled` must be true or false and defaults to
  false. With `enabled: true`, `k_factor_db`, `shadowing_sigma_db` and
  `shadowing_corr_distance_m` are required; K may be any finite number or -inf, the standard
  deviation must be 0 or more, the correlation distance more than 0, and the wave counts positive
  integers. Errors are `scenario.ScenarioError`, like the loader's. With fading off, the other
  values are not read (see "For the coordinator", item 2, for why).
- **`rf_prop/link.py`**, only the parts the brief gives me: the `LinkResult` fields
  `shadowing_db` and `fading_db` (default 0.0, added at the end of the class so nothing that
  builds a `LinkResult` by position breaks), the property `faded_power_dbm`
  (`received_power_dbm - shadowing_db - fading_db`) and the method `Link.faded_power`. It calls
  `received_power`, builds the `FadingField` on its first call and keeps it on the `Link`, and
  fills the two fields from the platform's reported position. With fading off it returns
  `received_power`'s result untouched. A median of -inf dBm stays -inf.
- **`pyproject.toml`**: `scipy>=1.10` added to `dependencies`, as the brief pre-approves. It
  supplies the noncentral chi-square and the Kolmogorov-Smirnov test. Tested with scipy 1.18.1.

## How it was checked

Each statistical test allows 4 standard errors (a two-sided chance of about 6 in 100,000 that a
correct model fails), plus, where stated, the known bias of a finite sum of waves. The standard
errors come from the spread of the per-seed estimates across independent seeds, so they include
the variation from one field to the next and not only the sampling noise within one field. Each
test also caps the standard error, so a broken estimator cannot pass by being noisy. Seeds are
fixed, so a test gives the same verdict on every run. The figures below are from the test sizes
(printed by a script that repeats the tests' computations). The correlation and standard deviation
tests were also run with ten times the seeds (`RF_PROP_FADING_TEST_SCALE=10`, an environment
variable the test file reads), which tightens the tolerances by about 3 times; all 7 passed, in 41 s.

**Check 1: fast fading is Rician, with median loss 0 dB.** `test_fast_fading_is_rician`:
for K = -inf, 0, 6 and 12 dB, three seeds each, 20,000 positions spread over 4 km by 4 km by
130 m (so almost no two are within half a wavelength), the power gain recovered from the public
loss is tested against the noncentral chi-square (the exponential for Rayleigh) with the
Kolmogorov-Smirnov test. The threshold is the 0.1% critical value, 1.95/sqrt(n) = 0.0138, plus
0.002 for the 64-wave sum, which is not exactly Gaussian: I measured its power distribution at a
distance of 0.0016 from the exponential (2,000,000 sums of 64 random phasors). Found: distances
0.0036 to 0.0063, against a threshold of 0.0158. Sensitivity: tested against the law for a K 2 dB
higher (0 dB for the Rayleigh case), the distances were 0.035 to 0.066, so a 2 dB error in K
would fail.
`test_fast_fading_median_is_zero_db` (60,000 positions): the fraction of negative losses was
0.5027 for Rayleigh and 0.4994 for K = 6 dB (tolerance 0.0102 around 0.5), and the median loss
-0.036 and +0.005 dB. `test_median_gain_against_direct_simulation` checks the `G_median` formula
independently of scipy's parametrization, against 400,000 Rician samples built from the definition,
for five K.

**Check 2: correlation with distance.** All over 100 seeds (fast fading) or 300 seeds
(shadowing), 500 pairs of positions per seed, each pair in a random direction (3-D for fast fading,
horizontal for shadowing).

| Fast fading, separation (wavelengths) | 0.1 | 0.25 | 0.5 | 0.715 | 1.0 | 1.5 |
|---|---|---|---|---|---|---|
| sin(kd)/(kd) | 0.936 | 0.637 | 0 | -0.217 | 0 | 0 |
| Complex field, measured | 0.933 | 0.632 | 0.001 | -0.214 | 0.004 | 0.003 |
| standard error | 0.004 | 0.004 | 0.003 | 0.004 | 0.003 | 0.003 |
| Power, Rayleigh, theory | 0.875 | 0.405 | 0 | 0.047 | 0 | 0 |
| Power, Rayleigh, measured | 0.874 | 0.407 | 0.009 | 0.041 | -0.004 | 0.004 |
| Power, K = 6 dB, theory | 0.929 | 0.611 | 0 | -0.188 | 0 | 0 |
| Power, K = 6 dB, measured | 0.928 | 0.614 | 0.005 | -0.192 | -0.001 | 0.002 |

The complex-field row is the statement in section 13 itself: the average of s(x) s*(x + d) is
sin(kd)/(kd) (`test_fast_fading_field_correlation_is_sinc`); it reads the internal scattered field,
because the public loss has lost the phase. Its imaginary part was within 0.005 of 0. The power
rows test the public output (`test_fast_fading_power_correlation`); the theory for the correlation
coefficient of G = |a + b s|^2 is ((1 - 1/N) rho^2 + 2K rho) / ((1 - 1/N) + 2K), with rho the sinc
above, which I derived (the 1/N is the fourth moment of a finite sum of unit phasors) and give in
the test's docstring. Standard errors of the power rows were 0.001 to 0.005. Every value is within
1.9 standard errors of theory.

| Shadowing, separation (m) | 2 | 5 | 20 | 40 | 80 |
|---|---|---|---|---|---|
| exp(-d/20 m) | 0.905 | 0.779 | 0.368 | 0.135 | 0.018 |
| measured | 0.901 | 0.776 | 0.370 | 0.130 | 0.015 |
| standard error | 0.0035 | 0.0035 | 0.0033 | 0.0033 | 0.0027 |

(`test_shadowing_correlation_is_exponential`; the estimator is the mean of S(x) S(x + d) divided
by sigma squared; every value is within 1.6 standard errors.) Sensitivity: a correlation distance of 22 m instead of 20 m would give 0.797 at
5 m and 0.403 at 20 m, 6 and 10 standard errors away, so a 10% error would fail.

**Check 3: shadowing's standard deviation and median.** `test_shadowing_sigma_and_median`, 200
seeds, 1000 positions per seed over 6 km by 6 km, sigma 5 dB: the mean square was 24.99 dB squared
(standard error 0.08), so the standard deviation is 4.999 dB; the fraction below 0 dB was 0.5000
(standard error 0.0012). The same test checks that the values are normal: 25 points 1 km apart
per seed, 5000 values pooled, Kolmogorov-Smirnov distance 0.009 against a normal with standard
deviation 5 dB (threshold 0.028). That normality check is weak: it would not reject a standard
deviation of 5.25 dB (distance 0.018). The standard deviation itself is pinned by the mean square,
to about 0.03 dB.

**Check 4: reproducibility.** `test_same_seed_same_fields`: two fields from the same seed are
identical (`numpy.array_equal`) for both transmitters at 50 positions; a different seed differs at
every one of them; the two transmitters of one scenario differ from each other.
`test_adding_a_transmitter_leaves_others_unchanged`: a third transmitter appended leaves the first
two identical. `test_draw_order_and_counts` rebuilds the second transmitter's waves from the two
streams themselves, so the order and counts of draws in section 13 are tested and not just
implied. `test_values_are_stable_across_machines` compares four positions' values with numbers
recorded on this Mac (numpy 2, arm64) to 1e-9 dB; run on another machine, it is the check that
the same seed gives the same fields there. I have run it on this machine only.

One limit: a position evaluated alone and the same position evaluated in a batch agree to 5e-11
dB, not bit for bit. The cause is `geometry.geodetic_to_enu`, whose matrix product rounds
differently for different batch sizes (up to 1e-12 m, measured over 3000 points). The same call
repeated is identical. `test_broadcast_shapes_and_dtype` holds it to 1e-9 dB.

**Check 5: with fading off, every existing result is unchanged.** Two ways:

1. Against the code before this task. A script evaluated `received_power` at 150 positions on a
   synthetic hilly site (a 5% slope plus 30 m undulations), within 3 km, with random attitude,
   for the isotropic and the hanging half-wave dipole antennas, once with `origin/main`'s
   `rf_prop` and once with this branch. All 20 fields of all 300 results were identical, NaN
   for NaN; 132 of the 150 positions used the far model, and one (straight above the transmitter
   with the dipole) gave -inf dBm. This was a script, not a test, because a test cannot run the
   old code.
2. In the tests (`test_disabled_is_bit_for_bit`): with fading off, `faded_power` returns exactly
   `received_power`'s result in every field, with both new fields 0.0 and
   `faded_power_dbm == received_power_dbm`; and with fading on, `received_power` is still identical
   to the result with fading off. `test_faded_power_uses_the_platform_position` checks that the
   two fields are the field values at the platform's reported position (also with the antenna
   hanging 4.6 m below it), and `test_minus_inf_median_stays_minus_inf` the dipole null.

All 528 tests that existed before pass unchanged, including `tests/test_contract.py`.

**Also tested:** settings errors (13 cases), the YAML spelling `-.inf`, broadcasting and 0-d output
for scalars, zeros of the broadcast shape when off, unknown transmitter ids and out-of-range
positions raising `ValueError`, and that fast fading changes with height while shadowing takes no
height at all.

## What the field looks like

Seed 12345, K = 6 dB, shadowing standard deviation 5 dB, correlation distance 20 m, 173.3 MHz
(wavelength 1.73 m), the platform moving due east from the site's reference point (positive is
weaker signal):

| East (m) | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Shadowing (dB) | +8.01 | -4.10 | -2.10 | -0.42 | +0.70 | -4.05 | -0.38 | +5.69 | +0.41 | -2.12 | +3.22 |

| East (m) | 110 | 120 | 130 | 140 | 150 | 160 | 170 | 180 | 190 | 200 |
|---|---|---|---|---|---|---|---|---|---|---|
| Shadowing (dB) | +2.60 | +4.80 | -0.67 | -2.11 | -1.59 | -3.46 | -3.68 | -3.04 | +1.23 | -8.35 |

Fast fading on the same line at 100 m above mean sea level:

| East (m) | 0 | 0.25 | 0.5 | 0.75 | 1.0 | 1.25 | 1.5 | 1.75 | 2.0 | 2.25 | 2.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fast fading (dB) | +4.37 | +4.30 | +3.42 | +1.98 | +0.66 | -0.07 | -0.14 | +0.32 | +1.14 | +2.16 | +3.14 |

| East (m) | 2.75 | 3.0 | 3.25 | 3.5 | 3.75 | 4.0 | 4.25 | 4.5 | 4.75 | 5.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| Fast fading (dB) | +3.63 | +3.12 | +1.99 | +0.99 | +0.36 | -0.03 | -0.27 | -0.37 | -0.35 | -0.21 |

At K = 6 dB, 80% of fast-fading values fall between -3.0 and +4.6 dB and 1.4% of positions lose
more than 10 dB; for Rayleigh, -5.2 to +8.2 dB and 6.7% (60,000 positions, from the median check).
The shadowing row jumps 12 dB in its first 10 m. That is the exponential correlation, which is rough
at short range: neighbors 1 m apart differ with a standard deviation of
sqrt(2 x 25 x (1 - exp(-1/20))) = 1.6 dB at these settings.

## What is open, and what was not checked

- The cross-machine check (`test_values_are_stable_across_machines`) has run on one Mac only.
- Normality of shadowing is checked only weakly (above). The Gaussian claim rests mostly on the
  construction: a sum of 200 waves of equal amplitude with independent random phases.
- I did not check the fields with more than one frequency in a scenario beyond the code path (each
  transmitter's wavelength comes from its own `frequency_hz`).
- Speed: 1.7 ms per 1000 positions for fast fading and 2.1 ms for shadowing on this Mac
  (64 and 200 waves, 100,000 positions). A signal
  volume does not use fading, so this matters only for projects that call `faded_power` per
  pulse; I did not profile that.

## For the coordinator

1. **Signatures for `tests/test_contract.py`:**
   ```python
   from rf_prop import fading
   # a new test (fading has no module-level functions in the contract):
   assert list(inspect.signature(fading.FadingField).parameters) == ["scenario"]
   assert isinstance(inspect.getattr_static(fading.FadingField, "enabled"), property)
   assert list(inspect.signature(fading.FadingField.shadowing_db).parameters) == ["self", "transmitter_id", "lat_deg", "lon_deg"]
   assert list(inspect.signature(fading.FadingField.fast_fading_db).parameters) == ["self", "transmitter_id", "lat_deg", "lon_deg", "amsl_m"]
   assert list(inspect.signature(link.Link.faded_power).parameters) == ["self", "transmitter", "platform", "attitude"]
   assert isinstance(inspect.getattr_static(link.LinkResult, "faded_power_dbm"), property)
   # and in test_spec_fields, add "shadowing_db" and "fading_db" to the LinkResult names.
   ```
   The module also has names outside section 13: `FadingField.settings` and
   `FadingField.median_gain`, `read_settings`, `rician_median_gain`, `FadingSettings`, and the
   constants for the stream names and default wave counts. They are there for the tests and for a
   fitting task; leave them out of the contract unless you want them public.
2. **The example scenario's `fading` section is not section 13's.**
   `tests/data/scenarios/example-ponui.yaml` has `k_factor_db: {min: 3, max: 12}` and
   `shadowing_sigma_db: {min: 4, max: 8}`, with no `enabled` and no correlation distance. It loads
   only because I read the values when `enabled` is true and not otherwise (unknown keys are still
   rejected); `test_example_scenario_placeholder_section_loads_as_off` covers that. Section 13
   does not say whether a disabled section must still be valid. I suggest updating the example to
   the new form, for example `enabled: false` with numbers, and deciding whether values are checked
   when disabled. If they should be, it is a one-line change in `read_settings`.
3. **No way to switch fast fading off alone.** `k_factor_db: .inf` would mean "no scattered part",
   but the formula gives NaN there, so I reject it with a message. Shadowing alone is possible only
   with a large K (at 30 dB, 98% of positions have fast fading within ±0.45 dB, and all of
   50,000 within ±0.9 dB). Fast fading alone works with
   `shadowing_sigma_db: 0`. If a fit or a sweep wants shadowing alone, section 13 could allow
   `.inf` to mean zero fast fading.
4. **One field is one realization.** The checks above average over many seeds. A single
   transmitter's field, over a 6 km square, has a correlation at a given distance that scatters by
   about 0.06 (one standard deviation, from the per-seed spread at 500 pairs) around
   exp(-d/d_c), and over a few hundred meters (one flight area) the scatter is larger, because the
   longest waves do not average out there. A fit in uavrt_sim that compares one site's residuals
   with the ensemble formula should allow for that.
5. **`Link.faded_power` keeps its `FadingField` as `self._fading_field`,** set on the first call,
   because `Link.__init__` is not mine to change. You may prefer to build it in `__init__`. The
   import of `fading` is inside the method for the same reason.
6. **The `slow` marker.** The brief suggests marking a longer check `slow`, but the marker would
   have to be registered in `pyproject.toml`'s pytest section, which is not mine. Instead the test
   sizes fit the time budget, and `RF_PROP_FADING_TEST_SCALE=10 python -m pytest tests/test_fading.py`
   runs the correlation and standard deviation checks with ten times the seeds (41 s for those
   7 tests).
7. **Results for the same inputs:** unchanged (check 5). `LinkResult` gains two fields at its end,
   so `dataclasses.asdict` of a result has two more keys; nothing in `rf_prop` serializes it that
   way (I searched), but a project's truth log might.
8. **Doubts about section 13's physics:** none that change the implementation. Two consequences
   worth knowing when fitting: the reported position is used, so GPS error of a few meters (several
   wavelengths) makes fast fading at the true and reported positions unrelated; and the exponential
   correlation makes shadowing change by 1.6 dB (one standard deviation) between points 1 m apart
   at sigma 5 dB, d_c 20 m.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
