# Report: task rp3-1, the transmitter pattern

The transmitter pattern of contract section 15 is built and tested: a smooth loss, drawn at
random per transmitter or given as measured, that depends on the azimuth and elevation from the
transmitter to the receiving antenna. ("The contract" is `docs/INTERFACES.md`; "section 15" is its
section on the transmitter pattern.) `Link.faded_power` now fills `LinkResult.pattern_db`, and
`faded_power_dbm` subtracts it. With the section absent or off, every result is bit for bit what
it was: 600 results from `received_power` and `faded_power`, 27,000 values in all, compared
before and after the change, with no difference.

**One existing test now fails, and I could not avoid it.** The brief asks me to keep the
scenario's `transmitter_pattern` section and each transmitter's `pattern` block on the scenario
objects. That adds one field to `TransmitterSpec` (`pattern`) and one to `ScenarioSpec`
(`transmitter_pattern`), and `tests/test_contract.py`'s `test_spec_fields` asserts the exact
field lists of both classes. I may not edit that file, so `python -m pytest -m "not network"`
gives 733 passed and that 1 failed. The fix is to append the two names to the two lists ("For
the coordinator", item 1). Following the batch's rule for a test that will not pass, I stopped
here, pushed, and opened the draft pull request; the work itself is complete.

## What I did

- **`rf_prop/transmitter_pattern.py`** (new). `TransmitterPattern(scenario)` reads and checks
  the section and every transmitter's `pattern` block, draws the patterns, and offers `enabled`,
  `harmonics(transmitter_id)`, `pattern_db(transmitter_id, azimuth_deg, elevation_deg)` and, beyond
  the contract, `settings(transmitter_id)` (the resolved band, taper and harmonics). Module-level
  helpers, also used by the tests: `azimuth_sum_db`, `elevation_weight`, `draw_coefficients` and
  `scaled_harmonics`.
  - The formula is section 15's: `pattern_db = -w(e) * sum a_m cos(m (az - phi_m))`, with `w` 1
    in the band, `cos^2(90 deg * x)` over the taper (`x` the angle into the taper over
    `taper_deg`), and exactly 0 from the taper's end on.
  - The draw: each transmitter takes `rng.stream(seed, "tx_pattern/<id>").standard_normal((4, 2))`,
    row m-1 giving `c_m = x_m + j y_m`, whatever its `harmonics`. The first M give amplitudes
    proportional to `|c_m|` and `phi_m = arg(c_m)` in degrees, put in [0, 360). One factor scales
    all amplitudes so the range of `sum a_m cos(m (az - phi_m))` over the azimuths 0, 0.25, ...,
    359.75 degrees equals `peak_to_peak_db`. A transmitter with `measured` draws nothing, and one
    whose pattern is off draws nothing either (its stream is its own, so that changes no one else).
  - Settings: unknown keys are rejected in the section, in each block and in each `measured`
    entry, with the section on or off. With the section on, a transmitter's values override the
    section's, which override the defaults (2 harmonics, band 0 to 80 degrees, taper 10 degrees).
    Checked: `harmonics` a whole number 1 to 4; `peak_to_peak_db` and every `amplitude_db` finite
    and at least 0; `elevation_high_deg + taper_deg` at most 90; `measured` orders 1 to 4, each at
    most once; an enabled transmitter with no `peak_to_peak_db` from its block or the section and
    no `measured` list fails with a message naming it. Errors are `ScenarioError`, as for the
    fading section.
- **`rf_prop/link.py`**: the field `LinkResult.pattern_db` (default 0.0), its subtraction in
  `faded_power_dbm`, and `Link.faded_power` filling it. `received_power` and the batch are
  untouched.
- **`rf_prop/scenario.py`**: `TransmitterSpec.pattern` (the block as given, or None) and
  `ScenarioSpec.transmitter_pattern` (the section as a dict, `{}` when absent, as `fading` is);
  the loaders accept the two keys. The loader only checks that a `pattern` block is a mapping; its
  contents are checked in `transmitter_pattern.py`, as the brief asks.
- **`tests/data/scenarios/example-ponui.yaml`**: a `transmitter_pattern` section (off, with
  placeholder values, as the example's `fading` section is) and a `pattern` block on its
  transmitter, with `measured` shown as a comment. With the section off it changes nothing.
- **`tests/test_transmitter_pattern.py`** (new): 64 tests, 1.5 seconds.
- `rf_prop/rng.py`: nothing; the stream names are listed in the contract, not there.

### How the direction is found

`faded_power` turns the receiver's line of sight around: the azimuth from the transmitter is
`(azimuth_rx_to_tx_deg + 180) mod 360` and the platform's elevation above the transmitter's
horizon is `-elevation_at_rx_deg`, both from the `LinkResult` that `received_power` returns. That
treats the two local verticals as parallel. They differ by the ground distance over the earth's
radius, so the elevation is off by about `d / R`: 0.0045 degrees at 500 m, the edge of the
validated range. The azimuth is off by the convergence of the meridians, at most `d tan(lat) / R`:
0.0063 degrees at 500 m and 54.4 degrees north. A test compares both with `geometry.look_angles`
computed from the transmitter's own position, at ground distances up to 2 km, and finds them
within those bounds. In the pattern they are negligible: the steepest change with elevation is
`pi / (2 taper_deg)` of the term per degree, so 0.0045 degrees moves a 10 dB pattern by at most
0.007 dB; the azimuth error moves the example pattern below by at most 0.001 dB (its slope bound,
`sum m a_m`, is 9.7 dB per radian).

The direction is the one `LinkResult` carries: toward the **receiving antenna**, which hangs
`height_below_platform_m` below the platform's reported position. Azimuth is the same either way;
elevation is not. With uavrt_sim's 4.6 m drop, a platform 60 m up and 50 m out is at 50.2 degrees
but its antenna at 47.9. Fading, by contrast, uses the reported position (section 13 says so).
Section 15 says "the platform"; see "For the coordinator", item 3.

### The batch

`Link.received_power_batch` has no option for faded power (shadowing and fading are 0 there), so,
as the brief says, I added nothing to it. A way to add it later: a keyword `faded=False`; when
true, fill `shadowing_db`, `fading_db` and a new `pattern_db` array with the same calls
`faded_power` makes, using the batch's own `azimuth_rx_to_tx_deg` and `elevation_at_rx_deg` turned
around as above. For the pattern the transmitter's id is the same for every row of the batch,
since one `TransmitterSpec` is moved to N positions; the pattern does not depend on position, so
every row gets the same pattern, evaluated in its own direction.

## How it was checked

Each item of section 15's list of checks, with the test that makes it (all in
`tests/test_transmitter_pattern.py`). Exact quantities (a zero mean, a set range, a weight of 1 or
0) are checked to 1e-10 dB, a few hundred times the float64 rounding of a sum of 1440 terms near
10 dB (1440 x 10 x 1.1e-16 = 1.6e-12 dB). Bounds are checked against the bound itself, with the
same allowance.

| Check in section 15 | How | Found |
|---|---|---|
| Formula against a hand computation | A measured pattern (5 dB toward 16 degrees, 2 dB second harmonic toward 100 degrees) at azimuth 40 degrees, worked by hand inside the band, halfway into both tapers (w = 1/2) and a quarter of the way in (w = cos^2 22.5 degrees) | Agrees to 1e-12 dB |
| Zero mean over azimuth | Mean over the 1440-point grid, 20 seeds, 1 to 4 harmonics | Below 1e-10 dB |
| Exact peak-to-peak for drawn patterns | Range on the 0.25-degree grid, 10 seeds, 1 to 4 harmonics, 0.5, 10 and 25 dB. Also on a 0.001-degree grid, where it may exceed the set size by at most `sum m^2 a_m (h/2)^2` (h the grid step in radians; the grid point nearest the maximum and the minimum is at most h/2 away) | Equal to 1e-10 dB on the grid; within the bound off it |
| Slope bound | Difference quotients over 0.001 degrees all the way round, 10 seeds, 1, 2 and 4 harmonics, against `sum m a_m` dB per radian (each quotient is the derivative somewhere between, by the mean value theorem); also that the largest is not trivially small | Within the bound |
| Continuity and taper at the band edges and at 90 degrees | `w` is 1 at both band edges, 1/2 halfway into each taper, 0 at and beyond each taper's end, falls steadily through the taper, for four bands; neighbors 0.001 degrees apart from -90 to 90 differ by at most `pi * 0.001 / (2 taper_deg)` (the cos^2 taper's steepest slope), and the pattern likewise; at 90 degrees the pattern is exactly 0 at every azimuth for three settings, and at -90 for a band reaching to -80 | All hold |
| Same seed same patterns, different seed different ones | Two transmitters, seeds 5, 5 and 6: identical harmonics and values for equal seeds, every harmonic different for the other seed, and the two transmitters different from each other | Holds |
| Adding, removing or reordering transmitters | Patterns for three transmitters compared with four other lists (two removed, reversed, one alone, two added in between) | Each transmitter's harmonics identical |
| Changing `harmonics` or `peak_to_peak_db` keeps directions | 1 to 4 harmonics at 1, 10 and 30 dB against 4 harmonics at 10 dB | Directions identical (exact equality); amplitude ratios equal to 1e-12 |
| Per-transmitter overrides and `enabled: false` | Three transmitters: one off (harmonics empty, zeros), one with its own size, harmonics and band, one on the section's values; a transmitter's own size with none in the section; blocks ignored while the section is absent or off | Each gets its own values |
| `measured` reproduced exactly | Two orders given out of order: `harmonics` returns exactly the given numbers, by order; values match the formula to 1e-12 dB; the band and taper overrides apply; the stream of the measured transmitter is never asked for (recorded by replacing `rng.stream`) | Holds |
| Section absent or disabled: every existing result bit for bit | In the tests: seven platform positions, section absent, off, and off with values, `faded_power` equal field for field to `received_power` with `pattern_db` 0.0; with the pattern on, `received_power` unchanged. Outside the tests: a script computed `received_power` and `faded_power` at 150 positions on a synthetic hilly site, for two transmitters, two receiving antennas (isotropic and a hanging half-wave dipole, which gives some -inf results), and fading off and on, before and after the change (600 pairs, every field) | No difference in any of 27,000 values |

Also tested: the draw's layout, rebuilt from the stream itself; values for seed 12345 at five
directions fixed to 1e-9 dB, as `tests/test_fading.py` does, so another machine must give the same
numbers; `faded_power`'s `pattern_db` equal to `pattern_db` at the turned-around angles, with a
transmitter whose pattern is off giving 0.0; the direction against the transmitter's own frame
(above); 24 malformed settings, each rejected with a message naming the key; shapes, dtype,
elevation beyond 90 degrees and unknown transmitters; the example scenario and a dict-built one
loading the section and blocks.

### What the example looks like

One drawn pattern (seed 12345, transmitter `a`, the defaults: 10 dB peak-to-peak, 2 harmonics,
band 0 to 80 degrees, taper 10 degrees). Its harmonics are 1.86 dB with its strongest direction
at 128.6 degrees and 3.92 dB at 134.8 degrees. Values are `pattern_db` in dB (positive is weaker)
by azimuth from the transmitter, every 30 degrees:

| Elevation | 0 | 30 | 60 | 90 | 120 | 150 | 180 | 210 | 240 | 270 | 300 | 330 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 30 | +1.19 | +3.68 | +2.70 | -1.48 | -5.25 | -5.12 | -1.14 | +3.13 | +4.06 | +1.43 | -1.56 | -1.65 |
| 70 | +1.19 | +3.68 | +2.70 | -1.48 | -5.25 | -5.12 | -1.14 | +3.13 | +4.06 | +1.43 | -1.56 | -1.65 |
| 85 | +0.59 | +1.84 | +1.35 | -0.74 | -2.62 | -2.56 | -0.57 | +1.56 | +2.03 | +0.72 | -0.78 | -0.82 |
| 90 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

At 30 and 70 degrees the weight is 1, so the rows are the same; at 85, halfway into the taper,
every value is halved; at 90 the term is gone. On the 0.25-degree grid the range is 10.00 dB,
strongest at 134.25 degrees and weakest at 231.5. The 30-degree samples miss both extremes, so the
table shows a range of 9.31 dB.

## Choices where section 15 is silent

- `taper_deg` must be above 0. A zero taper puts a step at the band's edge, and with
  `elevation_high_deg: 90` it leaves the term at full size straight overhead, which section 15
  rules out.
- The band below is checked as the band above is: `elevation_low_deg - taper_deg` may not be
  below -90, and `elevation_low_deg` may not exceed `elevation_high_deg`.
- An empty `measured` list is rejected (`enabled: false` turns a transmitter's pattern off).
  `strongest_azimuth_deg` may be any finite number and is used as given. A block with both
  `measured` and `peak_to_peak_db` or `harmonics` uses `measured` and ignores the other two,
  without a warning.
- With the section off, only unknown keys are rejected, in the section and in every block; values
  are not read, so a placeholder section does not stop a scenario loading, as with `fading`.
- `elevation_deg` beyond plus or minus 90 raises `ValueError`, as contract section 4 asks for an
  impossible input.

## What is open, and what was not checked

- The contract test fails on the field lists (top of this report).
- The batch has no faded power, so no pattern (above).
- Not checked: anything about the pattern's realism. No value is fitted, as section 15 says; the
  shape of a drawn pattern is only as good as the assumption of up to four harmonics of random,
  normally distributed size.
- Not checked: a `TransmitterSpec` with a `pattern` block can no longer be hashed (a dict field;
  `ScenarioSpec` already could not be, because of `fading`). Nothing in rf_prop hashes one, by a
  search of the code for `hash(` and caches; I did not check uavrt_sim.
- The bit-for-bit comparison used a synthetic site, not real elevation data. The pattern touches
  no code that reads elevation, so I expect the same with real data, but did not run it.

## For the coordinator

1. **`tests/test_contract.py`, `test_spec_fields`**: append `"pattern"` to the `TransmitterSpec`
   list and `"transmitter_pattern"` to the `ScenarioSpec` list. With that, the offline tests pass
   (733 pass now; the one failing test fails only on those lists). Both fields are new, last, and
   have defaults, so code that builds the specs positionally or by keyword is unaffected.
2. **Signatures to add** (all checked to hold on this branch):

   ```python
   from rf_prop import transmitter_pattern
   assert list(inspect.signature(transmitter_pattern.TransmitterPattern).parameters) == ["scenario"]
   assert isinstance(inspect.getattr_static(transmitter_pattern.TransmitterPattern, "enabled"), property)
   assert list(inspect.signature(transmitter_pattern.TransmitterPattern.harmonics).parameters) == ["self", "transmitter_id"]
   assert list(inspect.signature(transmitter_pattern.TransmitterPattern.pattern_db).parameters) == [
       "self", "transmitter_id", "azimuth_deg", "elevation_deg"]
   # and "pattern_db" in the LinkResult field names of test_spec_fields
   ```
3. **Direction to the antenna or to the platform.** Section 15 says "the direction from the
   transmitter to the platform"; the brief says to use the geometry `LinkResult` carries, which is
   toward the receiving antenna, and that is the direction the signal takes. I used the antenna.
   With a 4.6 m drop the elevations differ by a few degrees at short range (2.3 degrees at 50 m out
   and 60 m up), which matters near the taper. Worth one sentence in section 15 either way.
4. **The draw's layout** (`standard_normal((4, 2))`, row m-1 giving `x_m` and `y_m`) is not in
   section 15, which only says "four complex coefficients". If uavrt_sim or another project should
   be able to reproduce a pattern without rf_prop, the section could pin it.
5. **The choices listed above** (taper above 0, the band's symmetric lower check, an empty
   `measured` list rejected) could go into section 15 if you agree with them.
6. **`BatchResult`'s docstring** says every numeric `LinkResult` field is in the batch;
   `pattern_db` now is not (nor is it filled, like `shadowing_db` and `fading_db`). I do not own
   that docstring.
7. **Same inputs, same numbers**: no result changes for any scenario without an enabled
   `transmitter_pattern` section (27,000 values compared, above). With the section enabled, only
   `faded_power`'s `pattern_db` and `faded_power_dbm` change; `received_power`, the batch, the maps
   and the volumes do not.
