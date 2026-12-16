# Report: task rp1-2, batched link, shadowing covariance and edge cases

`Link.received_power_batch` now evaluates N transmitter positions against M platform positions
in one call and gives the same numbers as calling `Link.received_power` once per pair (the worst
difference found was 4.7e-11 dB, against the contract's 1e-6 dB; "the contract" is
`docs/INTERFACES.md`, section 14 for everything here). It is 3 to 9 times faster than the loop,
but it meets the localization project's target of "well under a second" for 100 by 100
transmitter positions against one platform position only when few pairs lie beyond the blend's
start (250 m). With 23% of pairs there it takes 0.57 s on the synthetic site and 0.72 s on
Graythwaite's lidar; with 81% there, 2.3 s on both. The rest of the time is ITU-R P.1812 itself:
the reference implementation, Py1812, takes 0.2 to 0.5 ms per path and is 74 to 83% of the batch's
time. As the brief asks, I stopped there and list the options below; one of them, running the
batch in 8 worker processes, gives 0.43 to 0.51 s with bit-identical numbers and needs no change
to rf_prop.

The null floor, `OutsideTerrainError` (raised by `received_power` too), the three shadowing
covariance functions, `k_factor_db: .inf` and `rf_prop.__version__` are built as section 14
specifies and tested. `received_power`'s results are unchanged, bit for bit, on 300 pairs.

**One existing test now fails, by design of section 14.** `tests/test_fading.py`'s
`test_bad_settings_rejected` has a case asserting that `k_factor_db: .inf` is rejected, which
section 14 now allows. I may not edit that file, so `python -m pytest -m "not network"` gives
615 passed and that 1 failed. The fix is to delete one line ("For the coordinator", item 1).

## What I did

- **`rf_prop/link.py`**: the `BatchResult` class and `Link.received_power_batch`, with helper
  methods (`_profile_block`, `_near_losses`, `_p1812`, `_gain_by_group`, `_gain_grouped`) and
  helper functions (`_vector`, `_attitude_groups`, `_blocks`). `received_power` is untouched.
  The batch repeats `received_power`'s arithmetic step by step, vectorized, in this order:
  1. The ground under each transmitter position is read once (one elevation lookup for all N).
  2. Ground distance, azimuth, elevation and slant range for all pairs, through the same
     `geometry` functions `received_power` calls, with arrays (one `look_angles` call per platform
     position).
  3. The terrain profile of each pair is built and read once. `received_power` builds the same
     profile twice: once for the near model's ground slope (contract section 6, rule 6) and once
     for the far model. The batch builds all profiles of a block of pairs together: one pyproj
     geodesic call for every point of every profile, then one elevation lookup, with the points
     placed exactly as `terrain.terrain_profile` places them (`ceil(length / spacing)` equal steps,
     both ends set to the given coordinates). Blocks hold at most 2^20 points, which bounds memory
     at about 100 MB and does not change any result.
  4. The near model (two-ray over the tilted plane) for all pairs of a block in one
     `tworay.two_ray` call, with the receiving antenna's gain evaluated for all rays at once; pairs
     whose platforms share an attitude share one call to `antenna.gain_toward`.
  5. The far model only where the blend weight is above 0, pair by pair: the same inputs
     (`terrain_model.p1812_inputs`) and the same call to Py1812's `bt_loss` as
     `terrain_model.terrain_loss`, with Py1812's debug log off. That log only writes intermediate
     values to a text buffer (I read `bt_loss`'s source: every use of `debug` is a `write` to the
     log), and skipping it, with the notes it feeds, saves about 0.18 ms per pair. A terrain model
     other than `p1812` goes through `terrain_loss` itself.
  6. The blend, with `received_power`'s fallback to the near model where the far model was
     skipped (platform less than 1 m above the ground under it), then EIRP, polarization, cover
     and cable losses as in contract section 3.
  `null_floor_dbm` and `outside` follow section 14. `attitude` takes None (level, heading north),
  one `Attitude`, or a sequence of M. Wrong lengths, arrays that are not 1-D, non-finite values,
  an unknown `outside` and a NaN floor raise `ValueError` naming the argument.
- **`rf_prop/terrain.py`**: `OutsideTerrainError(ValueError)`, now raised by `Dem._raise_uncovered`,
  the one place that raised `ValueError` for uncovered points. `Dem.elevation_amsl_m`,
  `Dem.source_name` and `terrain_profile` all raise it through there, so `received_power` does
  too. The message is unchanged: the count of uncovered points and the first one.
- **`rf_prop/fading.py`**: `shadowing_correlation`, `shadowing_covariance_db2` and
  `FadingField.shadowing_covariance_db2`, and `k_factor_db: .inf`. With K infinite the scattered
  part is dropped and the fast-fading loss is exactly 0 dB; the random draws are still taken, so
  shadowing and every other transmitter's fields are unchanged. The module docstring now says why
  the covariance is exactly the field's ensemble covariance, and why the matrix is positive
  semidefinite.
- **`rf_prop/__init__.py`**: `__version__` from the installed package's metadata ("unknown" for an
  uninstalled source tree). It reads 0.1.0, the version in `pyproject.toml`.
- **Tests**: `tests/test_link_batch.py` (25 tests) and `tests/test_fading_covariance.py`
  (15 tests), 4 s together.

## Where `received_power`'s time goes

Measured with Python's profiler (`cProfile`) over 200 calls per row, each share taken from the
profiler's cumulative times and scaled to the time per call measured without the profiler. Platform
60 m above the ground, distances spread evenly over the range given, azimuths spread around the
transmitter. Synthetic site: the level site of `tests/test_link.py`. Graythwaite: the validation
scenario `tests/data/scenarios/cumbria-validation.yaml`, Environment Agency 1 m lidar then GLO-30
(the 30 m Copernicus elevation model), tag A, hanging half-wave dipole. Michael's Mac (14 cores,
Python 3.12, numpy 2), one process.

| | synthetic, near (50 to 240 m) | synthetic, far (600 to 1500 m) | Graythwaite, near | Graythwaite, far |
|---|---|---|---|---|
| Time per call | 0.32 ms | 1.03 ms | 0.39 ms | 1.19 ms |
| Elevation reads | 30% | 15% | 36% | 26% |
| Profile geodesics and bookkeeping | 12% | 10% | 10% | 9% |
| Near model (two-ray and gains, and the 1 m correction) | 29% | 19% | 27% | 19% |
| Gain along the direct path | 7% | 2% | 7% | 2% |
| Far model: Py1812 `bt_loss` | 0 | 28% | 0 | 20% |
| Far model: wrapper (inputs, debug log, notes) | 0 | 18% | 0 | 16% |
| Geometry (distance, look angles) | 16% | 6% | 14% | 5% |
| Everything else | 6% | 3% | 5% | 3% |

Outside the profiler, `bt_loss` alone took 0.20 ms for a 250 m path (26 points), 0.30 ms for
600 m, 0.37 ms for 1.5 km and 0.50 ms for 3 km (300 calls each). On the lidar, elevation lookups
cost 0.7 µs per point when 100,000 or a million points are read in one call (each point is
converted to British National Grid and from Ordnance Datum Newlyn to EGM2008), against 1.5 µs per point inside `received_power` on the far paths of the profile table (0.31 ms per
call for two profiles of about 100 points each and the transmitter's point), where each lookup is
one profile and pays a fixed overhead. The design follows: everything but Py1812 vectorizes, and Py1812 is a cost per far pair
that this task may not reduce.

## How it was checked

**The batch against `received_power`, pair by pair.** `test_batch_matches_received_power`, six
configurations of 40 transmitter positions against 3 or 4 platform positions, 880 pairs:

| Configuration | Ground | Antenna | Also covers |
|---|---|---|---|
| flat, isotropic, transmitter at 5 cm | level | isotropic, hanging | |
| sloped, hanging dipole, horizontal | 15% slope, 6 m undulations | dipole 4.6 m below | horizontal polarization |
| sloped, body-fixed dipole, attitudes, transmitter at 1.5 m | 8% slope, 10 m undulations | dipole fixed to the body | three different attitudes; no 1 m correction |
| path clutter on a surface model | 10% slope | dipole | forest clutter on, zeroed on surface-model points (rule 3) |
| path clutter on bare earth, transmitter at 0.5 m | -5% slope, 8 m undulations | isotropic | forest clutter on and kept |
| under a cover, dipole | 3 m undulations | dipole 2 m below | canopy 8 m high, 30 m across |

Each has a transmitter straight below platform 0, 13 transmitters in each distance band (0.3 to
250 m, near model only; 250 to 500 m, the blend; 500 to 900 m, far model only), and, where the
antenna hangs at the platform (no drop), a platform 0.5 m above the ground, where the far model is
skipped. The test asserts that each configuration has pairs with blend weight 0, between 0 and 1,
and 1. Every field of `BatchResult` is compared with `received_power`'s: NaN must match NaN, an
infinity the same infinity, `far_in_validity_range` exactly, and the rest within 1e-6 in the
field's unit. The one exception is the azimuth straight above a transmitter, where the direction
has no horizontal part and the azimuth is rounding noise (it differed by 1.7e-5 degrees); the
power and losses there are compared as everywhere else. Found, over the 880 pairs: the largest
difference was 6.7e-13 dB (near loss and received power); ground distance, the blend weight,
`far_basic_loss_db` (Py1812's output) and the other inputs were bit-identical. On Graythwaite's
lidar with the validation scenario's dipole (a script, because the lidar is not in the repository:
100 transmitter positions within 1.2 km of tag A against 4 platform positions 30 to 120 m up, 400
pairs, 15% near only, 23% blended, 62% far only, one -inf), the largest difference was 4.7e-11 dB,
again with `far_basic_loss_db` bit-identical. The differences come from summing a profile's
slope in a different order, which the two-ray interference amplifies near a null.

To see that the comparison has teeth I broke the batch three ways and ran it: dropping the ground
slope failed 5 of the 6 configurations (the level one rightly passed); reversing the sign of the
height correction below 1 m failed 5 of 6; not zeroing clutter on surface-model points failed the
configuration that has them. `test_far_model_skipped_and_straight_overhead_cases_are_in_the_sample`
checks that the sample does contain -inf straight above a dipole and a skipped far model.

**`received_power` is unchanged.** A script evaluated `received_power` on 150 random pairs on a
synthetic hilly site (10% slope, 6 m undulations, forest clutter on a surface model, dipole 4.6 m
below the platform, random attitudes) and 150 on Graythwaite's lidar, once with `origin/main`'s code
and once with this branch's, each confirmed by printing the imported module's path. All 20 numeric
fields of all 300 results were identical, NaN for NaN; 238 of them used the far model. The existing
tests for `received_power` pass unchanged.

**The null floor** (`test_null_floor`). Without a floor, straight above a hanging dipole is -inf dBm
and `at_floor` is all False. With a floor of -150 dBm that one value becomes -150, `at_floor` is set
there only, every other field (blended loss +inf included) is identical to the unfloored result, and
the other powers are unchanged. A floor at the median of the finite powers replaces exactly the
values below it.

**Outside the terrain data.** `test_received_power_raises_outside_terrain_error`: a transmitter
1 degree outside the site, and a platform whose ground point is outside, both raise
`OutsideTerrainError`, with the count and first point in the message. A synthetic site with no data
in a strip 300 to 400 m east of the reference (`hole_case`) gives four kinds of transmitter: clear of
the strip, with paths that cross it, inside it, and near the reference. `test_outside_raise`: with
the transmitter inside the strip the call raises with "1 point(s) are not covered"; without it,
with the count of profile points and "3 transmitter-platform pair(s)"; it is still caught as a
`ValueError`. `test_outside_mask_matches_received_power_pair_by_pair`: with `outside="mask"`, the
valid pairs are exactly the expected 3 of 8; every float field is NaN on the masked pairs, the
validity flag and `at_floor` False; each valid pair matches `received_power` within 1e-6; and
`received_power` raises `OutsideTerrainError` for each masked pair and for no valid one.

**Shadowing covariance.**
- Against the formula (`test_correlation_is_the_exponential_formula`): 25 random positions within
  300 m, every element within 1e-9 of `exp(-d / 20 m)` with `d` from `geometry.ground_distance_m`.
  The tolerance is not 1e-12 because the function computes each pair's distance once and mirrors
  it, and the geodesic from j back to i differs by up to about 1e-10 m. Positions 20 m east and
  40 m north of a point give exp(-1) and exp(-2) to 1e-6. The covariance is exactly sigma squared
  times the correlation, through both functions and through `FadingField`; with fading off,
  `FadingField.shadowing_covariance_db2` is all zeros.
- Symmetric and positive semidefinite (`test_matrix_is_symmetric_and_positive_semidefinite`):
  300 random positions over 2 km, 200 clustered within 3 m (nearly coincident, the hardest case for
  rounding) and 200 in a line every 0.5 m, at correlation distances 5, 20 and 200 m. Exactly
  symmetric each time. The smallest eigenvalue was positive in every case, the smallest ratio to the
  largest being 2.4e-7 (clustered, 200 m); the test requires it not below -1e-9.
- Against the sampled field (`test_matches_sample_covariance_over_seeds`): 4000 seeds, 6 positions
  0 to 80 m apart in four directions, two transmitters, sigma 5 dB, correlation distance 20 m. The
  estimate of element (i, j) is the average over seeds of S_i S_j (the field's mean is 0 by
  construction). Each element's standard error is the spread of the 4000 products divided by
  sqrt(4000): 0.37 to 0.58 dB squared, against a value of 25 on the diagonal. The tolerance is 4
  standard errors, as in rp1-1's tests (a two-sided chance of about 6 in 100,000 that a correct
  model fails); the test also caps the standard error at 0.75 dB squared. Found: every element
  within 2.6 standard errors for one transmitter and 1.8 for the other. Row 0, model against
  measured: 25.00 / 25.09, 19.47 / 19.33, 15.16 / 14.99, 9.22 / 9.39, 3.38 / 3.39, 0.46 / -0.15.
  The cross-covariance between the two transmitters was within 1.7 standard errors of 0 (largest
  0.68 dB squared). Sensitivity, from the same samples: a sigma of 5.5 dB would be 12 standard
  errors off and fail; a correlation distance of 24 m (20% long) would be 4.4 off and only just
  fail, so this check pins the correlation distance to about 20%, no better. rp1-1's
  `test_shadowing_correlation_is_exponential` pins it more tightly (about 10%), and the formula
  test above checks the function itself exactly.

**`k_factor_db: .inf`** (`test_k_factor_plus_inf_means_no_fast_fading`): read from YAML, the
median gain is 1, fast fading is exactly 0 dB at 1000 positions, and shadowing is identical to a
field with K = 6 dB from the same seed. NaN is still rejected.

**`rf_prop.__version__`** equals `importlib.metadata.version("rf_prop")` (`test_version`).

**Signature** (`test_signature`): the argument names in order, `null_floor_dbm` and `outside`
keyword-only with defaults None and "raise", `attitude` defaulting to None.

## Speed

100 by 100 transmitter positions on a square grid centered on the reference (tag A at
Graythwaite), against 1 platform position over the center or 10 on a circle of radius 150 m, 60 m
above the ground; hanging half-wave dipole on both sites. "Share far" is the share of pairs whose
blend weight is above 0, where Py1812 runs. "Loop" is `received_power` timed on 200 random pairs
from the same set and scaled to all pairs. One process; the script is in the appendix.

| Site | Grid side | Platforms | Pairs | Share far | Batch | Per pair | Loop |
|---|---|---|---|---|---|---|---|
| synthetic | 0.5 km | 1 | 10,000 | 23% | 0.57 s | 0.057 ms | 5.2 s |
| synthetic | 0.5 km | 10 | 100,000 | 44% | 10.3 s | 0.103 ms | 60 s |
| synthetic | 1 km | 1 | 10,000 | 81% | 2.24 s | 0.224 ms | 8.1 s |
| synthetic | 1 km | 10 | 100,000 | 81% | 22.9 s | 0.229 ms | 88 s |
| synthetic | 2 km | 1 | 10,000 | 95% | 3.42 s | 0.342 ms | 10.2 s |
| synthetic | 2 km | 10 | 100,000 | 95% | 34.4 s | 0.344 ms | 106 s |
| Graythwaite | 0.5 km | 1 | 10,000 | 23% | 0.72 s | 0.072 ms | 5.6 s |
| Graythwaite | 0.5 km | 10 | 100,000 | 44% | 12.1 s | 0.121 ms | 66 s |
| Graythwaite | 1 km | 1 | 10,000 | 81% | 2.29 s | 0.229 ms | 9.1 s |
| Graythwaite | 1 km | 10 | 100,000 | 81% | 23.6 s | 0.236 ms | 90 s |
| Graythwaite | 2 km | 1 | 10,000 | 95% | 3.43 s | 0.343 ms | 11.7 s |
| Graythwaite | 2 km | 10 | 100,000 | 95% | 35.4 s | 0.354 ms | 112 s |

Profiling the 1 km, 1-platform batch: Py1812's `bt_loss` was 83% of the time on the synthetic site
and 74% on Graythwaite, `p1812_inputs` 5%, elevation lookups 1% and 9%. Everything other than the
far model cost about 0.05 ms per pair on Graythwaite (0.5 s of the 2.97 s under the profiler), so a
grid with no pair beyond 250 m would take about 0.5 s. Time grows with the number of far pairs and, more slowly, with their length.

### Options for meeting the target

The target cannot be met in one process for grids where most pairs are beyond the blend's start
without one of these. I recommend the first; it changes no number.

1. **Run the batch in worker processes.** Measured in the appendix's script, outside rf_prop: a pool
   of workers, each holding its own `Link`, splitting the 100 by 100 transmitter positions into
   chunks, the 1 km grid against one platform (81% far): 8 workers, 0.51 s synthetic and 0.43 s
   Graythwaite; 4 workers, 0.72 s and 0.66 s; identical numbers to the single call, bit for bit.
   The times exclude starting the pool, which includes opening the elevation data in each worker
   (1.5 s for Graythwaite's lidar in one process; not timed in the pool), so it pays when the pool
   lives across many calls, as in a search. Changes no number. The caller can do
   this today; rf_prop could offer it (a `workers` argument) only with a contract change.
2. **A faster implementation of P.1812** (compiled with numba, or vectorized across profiles). This
   rewrites the ITU's reference code, which `terrain_model.py` deliberately wraps unaltered, and
   would need its own validation against the ITU's published examples. Results would differ in the
   last digits at least. Large effort; I would not start it before trying option 1.
3. **Coarser far-model profiles** (for example 30 m spacing instead of 10 m). Py1812's time falls
   with the number of points (0.50 ms at 300 points to 0.20 ms at 26), so perhaps 1.5 to 2 times
   faster. Changes numbers wherever terrain detail between 10 and 30 m matters; contract section 6,
   rule 4 set 10 m to stop undersampling lidar.
4. **A table interpolated in distance and height** for the far model per transmitter position or per
   platform position. Fastest by far, but it is an approximation whose error depends on the terrain,
   and over real terrain the loss is not a smooth function of distance alone.
5. **Fewer far pairs**, decided by the caller: a coarse grid first, then fine cells only near the
   best candidates. No change to rf_prop.

## What was not checked

- The batch against `received_power` with a GLO-30 tile (the surface-model case was a synthetic
  file declared `surface: surface`), with more than one elevation source mixed along one profile,
  or with `terrain_model: itm` (which raises `NotImplementedError` in both, through the same
  `terrain_loss` call; not tested).
- Coverage holes where an elevation source has data but its datum conversion fails
  (`ElevationDataError`); that error passes through unchanged and is not masked.
- Speed on any machine but this one, and the batch's peak memory (bounded by design to blocks of
  2^20 profile points, about 100 MB, not measured).
- Many platform positions with few transmitters (a flight log against one transmitter): the batch
  works (tested with M = 4, and with N = 0 and M = 0 by hand), but `look_angles` is called once per
  platform position, about 40 µs each, so 10,000 platform positions add about 0.4 s. I did not time
  that case.
- The batch with fading: section 14 leaves it out; `shadowing_db` and `fading_db` are returned as
  zeros, which is what `received_power` gives.

## For the coordinator

1. **`tests/test_fading.py` contradicts section 14.** In `test_bad_settings_rejected`, delete the
   case `(settings(k_factor_db=math.inf), "k_factor_db"),`. With it, the offline tests give 615
   passed and 1 failed; without it, all pass. `tests/test_fading_covariance.py` has the replacement
   (`.inf` accepted and meaning exactly 0 dB; NaN still rejected).
2. **Signatures for `tests/test_contract.py`:**
   ```python
   fading: {
       "shadowing_correlation": ["corr_distance_m", "lat_deg", "lon_deg"],
       "shadowing_covariance_db2": ["sigma_db", "corr_distance_m", "lat_deg", "lon_deg"],
   },
   # methods
   link.Link.received_power_batch: ["self", "transmitter", "tx_lat_deg", "tx_lon_deg", "platform_lat_deg",
                                    "platform_lon_deg", "platform_amsl_m", "attitude", "null_floor_dbm", "outside"]
       # null_floor_dbm and outside keyword-only, defaults None and "raise"; attitude default None
   fading.FadingField.shadowing_covariance_db2: ["self", "lat_deg", "lon_deg"]
   # names
   link.BatchResult  # fields: every numeric LinkResult field, plus valid and at_floor
   terrain.OutsideTerrainError  # subclass of ValueError
   rf_prop.__version__
   ```
3. **Results changed for the same inputs: none.** `received_power` is bit-for-bit unchanged on 300
   pairs (above). The only behavior change in existing code is the exception's class: uncovered
   positions now raise `OutsideTerrainError`, a `ValueError`, with the same message, so every
   existing handler and test still catches it. For the CHANGELOG: "Batched link, shadowing
   covariance, `OutsideTerrainError`, `k_factor_db: .inf`, `__version__` (contract section 14).
   Results changed for the same inputs: none (checked bit for bit on 300 pairs, task rp1-2)."
4. **The batch's error message counts differently.** Section 14 asks for "the count of such
   positions and the first one". A batch that finds an uncovered transmitter position raises with
   the count of uncovered transmitter positions and stops there; otherwise it counts every uncovered
   profile point over all pairs (reading the remaining profiles without evaluating them) and also
   gives the number of pairs affected. I think that is what the section means, but say if not.
5. **Two copies of the link's arithmetic.** The batch repeats `received_power`'s steps rather than
   calling it, so a future change to `received_power` must be made in both places.
   `test_batch_matches_received_power` will fail if they drift, on the cases it covers. The
   alternative, rewriting `received_power` on top of the batch, would have risked its numbers, so I
   left it alone.
6. **Private names used across modules.** The batch calls `Dem._lookup` and `Dem._raise_uncovered`
   (`terrain.py`, which I own only for the exception) and `terrain_model._p1812_module`. If you
   would rather have public names for these, they are one-line wrappers.
7. **`BatchResult` field types.** `elevation_sources` (a tuple of names) and `notes` are not in it,
   as section 14 says for notes; I read "each numeric field" as leaving `elevation_sources` out too.
   `shadowing_db` and `fading_db` are there, as zeros.
8. **The timing script** is in the appendix below rather than a file in the repository, because the
   brief gives me no place for scripts. If you want it kept as a file, say where.
9. `rf_prop.__version__` reads 0.1.0 because `pyproject.toml` still says 0.1.0 while `main` has
   unreleased changes (fading and now this). A version bump at the next release fixes it.

<details>
<summary>Appendix: the timing script (run from the repository root, with the package installed; `--pool` for option 1)</summary>

```python
"""Speed of Link.received_power_batch (task rp1-2): 100 x 100 transmitter positions against 1 and 10
platform positions, on the synthetic flat site of tests/test_link.py and on Graythwaite (1 m lidar).

Run from the repository root with the package installed: python <this file>. Prints a Markdown table.
"""
import math
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, "tests")
import test_link as tl  # noqa: E402

from rf_prop import geometry, link, scenario  # noqa: E402
from rf_prop.types import Attitude, GeoPoint  # noqa: E402

PLATFORM_AGL_M = 60.0


def flat_site():
    site = tl.flat_site(Path(tempfile.mkdtemp()))
    sc, tag = tl.scenario(site)
    sc = replace(sc, receiver=replace(sc.receiver, antenna=replace(sc.receiver.antenna, pattern="half_wave_dipole")))
    return link.Link(sc), tag, GeoPoint(tl.LAT0, tl.LON0, 0.0)


def graythwaite():
    sc = scenario.load_scenario("tests/data/scenarios/cumbria-validation.yaml")
    tag = sc.transmitters[0]
    return link.Link(sc), tag, GeoPoint(tag.position.lat_deg, tag.position.lon_deg, 0.0)


def grid(origin, side_m, n=100):
    x = np.linspace(-side_m / 2, side_m / 2, n)
    e, nn = np.meshgrid(x, x)
    lat, lon, _ = geometry.enu_to_geodetic(e.ravel(), nn.ravel(), 0.0 * e.ravel(), origin)
    return lat, lon


def platforms(lk, origin, m):
    # m positions on a circle of radius 150 m around the grid's center (one at the center if m == 1).
    if m == 1:
        e = np.array([0.0]); nn = np.array([0.0])
    else:
        a = np.linspace(0, 2 * np.pi, m, endpoint=False)
        e, nn = 150 * np.sin(a), 150 * np.cos(a)
    lat, lon, _ = geometry.enu_to_geodetic(e, nn, 0 * e, origin)
    return lat, lon, lk.dem.elevation_amsl_m(lat, lon) + PLATFORM_AGL_M


def main():
    print("| site | grid side | platforms | pairs | share far (weight > 0) | batch time | per pair | loop estimate |")
    print("|---|---|---|---|---|---|---|---|")
    for name, mk in (("synthetic flat", flat_site), ("Graythwaite lidar", graythwaite)):
        lk, tag, origin = mk()
        lk.received_power_batch(tag, *grid(origin, 100, 3), *platforms(lk, origin, 1))  # warm up
        for side in (500.0, 1000.0, 2000.0):
            lat, lon = grid(origin, side)
            for m in (1, 10):
                plat, plon, pam = platforms(lk, origin, m)
                t = time.perf_counter()
                b = lk.received_power_batch(tag, lat, lon, plat, plon, pam)
                dt = time.perf_counter() - t
                share = float(np.mean(b.blend_weight > 0))
                # A loop over received_power on 200 random pairs, scaled to all pairs.
                rng = np.random.default_rng(0)
                ii = rng.integers(0, lat.size, 200); jj = rng.integers(0, m, 200)
                t = time.perf_counter()
                for i, j in zip(ii, jj):
                    lk.received_power(replace(tag, position=GeoPoint(float(lat[i]), float(lon[i]))),
                                      GeoPoint(float(plat[j]), float(plon[j]), float(pam[j])), Attitude(0, 0, 0))
                loop = (time.perf_counter() - t) / 200 * b.valid.size
                print(f"| {name} | {side/1000:g} km | {m} | {b.valid.size} | {share:.0%} | {dt:.2f} s | "
                      f"{dt/b.valid.size*1e3:.3f} ms | {loop:.1f} s |", flush=True)




# --- Option measured for the coordinator, not part of rf_prop: the same batch split over worker processes.
_WORKER = {}


def _init_worker(which):
    lk, tag, origin = {"flat": flat_site, "gray": graythwaite}[which]()
    _WORKER.update(lk=lk, tag=tag)


def _work(args):
    lat, lon, plat, plon, pam = args
    b = _WORKER["lk"].received_power_batch(_WORKER["tag"], lat, lon, plat, plon, pam)
    return b.received_power_dbm


def pool_timing(workers=(4, 8)):
    from concurrent.futures import ProcessPoolExecutor
    print("\n| site | grid side | platforms | workers | time (pool already started) | same numbers |")
    print("|---|---|---|---|---|---|")
    for which, mk in (("flat", flat_site), ("gray", graythwaite)):
        lk, tag, origin = mk()
        lat, lon = grid(origin, 1000.0)
        plat, plon, pam = platforms(lk, origin, 1)
        ref = lk.received_power_batch(tag, lat, lon, plat, plon, pam).received_power_dbm
        for k in workers:
            with ProcessPoolExecutor(k, initializer=_init_worker, initargs=(which,)) as ex:
                list(ex.map(_work, [(lat[:2], lon[:2], plat, plon, pam)] * k))  # start and warm every worker
                parts = np.array_split(np.arange(lat.size), 4 * k)
                t = time.perf_counter()
                out = np.concatenate(list(ex.map(_work, [(lat[p], lon[p], plat, plon, pam) for p in parts])))
                dt = time.perf_counter() - t
            same = bool(np.array_equal(out, ref))
            print(f"| {which} | 1 km | 1 | {k} | {dt:.2f} s | {same} |", flush=True)


if __name__ == "__main__":
    if "--pool" in sys.argv:
        pool_timing()
    else:
        main()
```

</details>
