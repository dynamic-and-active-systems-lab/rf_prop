# Interface contract

The rules every part of `rf_prop` follows where it meets another part, and that projects built
on it (uavrt_sim first) rely on: units, frames, signs, function signatures and file formats.

**Owner:** the coordinator. Tasks read it and do not edit it. A task that thinks something
here is wrong or missing says so under "For the coordinator" in its report and works around it
until the coordinator answers. The function signatures and spec fields are also enforced by
`tests/test_contract.py`, which every task must keep passing.

Split from uavrt_sim's contract on 2026-12-15. References to tasks (w1-1, w2-6 and so on) are to
uavrt_sim's task reports, in its `docs/reports/`, where each piece was built and checked. Words:
the **transmitter** is near the ground (a wildlife tag, a beacon); the **receiver** is on an
airborne **platform** (a drone), whose reported position is what the link takes.

---

## 1. Units and names

Every numeric argument, field and file key carries its unit as a suffix. A name with no suffix
is dimensionless. This is the rule that prevents most integration bugs, so it has no exceptions.

| Suffix | Unit | Notes |
|---|---|---|
| `_m` | meters | Never kilometers, even where a model's own code wants km. Convert inside the wrapper. |
| `_deg` | degrees | Never radians in an interface. Convert inside the function. |
| `_hz` | hertz | 150 MHz is `150e6`, never `150`. |
| `_s` | seconds | |
| `_db` | decibels, a ratio | Losses are positive. A loss of 100 dB means the signal is 100 dB weaker. |
| `_dbi` | decibels relative to an isotropic antenna | Antenna gain. Never dBd. |
| `_dbm` | decibels relative to 1 milliwatt | Powers. Never dBW. |
| `_dbm_per_hz` | dBm in 1 Hz of bandwidth | Noise density. |
| `_pct` | percent, 0 to 100 | Never a 0-to-1 fraction. |
| `_s_per_m` | siemens per meter | Ground conductivity. |

Heights add a reference before the unit: `_amsl_m` (above mean sea level), `_agl_m` (above
ground level) or `_above_takeoff_m` (above a take-off point, as flight logs record it). A bare `height_m` is allowed only where the reference is defined right beside it
(clutter height, for example, is always above ground).

## 2. Frames, positions and angles

**Horizontal position:** WGS84 latitude and longitude in degrees, north and east positive.

**Height above mean sea level** is relative to the EGM2008 geoid, which is the datum of the
default elevation data (Copernicus GLO-30). PX4 reports altitude above mean sea level too. If a
data source uses another datum (a national lidar model, for example), the terrain module
converts it and says how in its report.

**Height above ground** is measured from the ground directly below the point, from the
elevation data, unless a function says otherwise. One exception matters: in the two-ray model the
ground is a plane through the transmitter's ground point, tilted to the terrain's slope along the path
(section 6, rule 6), so the heights in a two-ray call are measured perpendicular to that plane, not
above the ground under the platform. The link module (section 6) does that conversion; the two-ray
module never sees terrain.

**Local frame:** east-north-up (ENU), meters, with its origin at a `GeoPoint`, normally the
site's reference point.

**Azimuth:** degrees clockwise from true north, 0 to 360.

**Elevation angle:** degrees above the observer's local horizontal, -90 to 90, along the
straight line between the points. No atmospheric refraction in interfaces; a terrain model
applies its own internally.

**Ground distance:** the geodesic on the WGS84 ellipsoid between the two points' horizontal
positions. The blend and the two-ray model both use this distance.

**Vehicle attitude** (`types.Attitude`) is PX4's: body frame forward-right-down, rotations
applied yaw then pitch then roll, yaw clockwise from true north, pitch positive nose up, roll
positive right wing down.

**Antenna frame** (`types.AntennaPattern`): +z runs along the antenna's main axis from the feed
point toward the tip of the element. theta is measured from +z, 0 to 180 degrees. phi is
measured from the antenna's +x reference direction toward +y, right-handed, 0 to 360 degrees.
For the hanging monopole, +z points down the whip and +x is the platform's forward direction
projected onto the horizontal. A hanging antenna is not tilted by the platform's roll or pitch; only
swing (a later phase) tilts it.

## 3. Quantities and how they combine

The transmitter is an isotropic radiator described by its **EIRP** (effective isotropic radiated power,
`eirp_dbm`): transmit power plus antenna gain. Never ERP, which is relative to a dipole and
differs by 2.15 dB.

**The quantity that gets blended** is the *link loss*: the loss from an isotropic transmitter to
the terminals of the receiving antenna, including that antenna's gain. Both models
produce it:

- Two-ray, called with the receiving antenna's amplitude gain: `link_loss_db = transmission_loss_db`.
  Each ray gets the antenna gain in its own direction.
- The terrain model, which only knows isotropic antennas:
  `link_loss_db = basic_loss_db - rx_gain_dbi`, with the gain taken toward the direct
  line-of-sight direction from the platform to the transmitter. This is an approximation (section 9).

Then:

```
received_power_dbm = eirp_dbm - polarization_loss_db - link_loss_db - tx_cover_loss_db - cable_loss_db
snr_db (in 1 Hz)   = received_power_dbm - noise_floor_dbm_per_hz
```

`tx_cover_loss_db` is the loss in the vegetation over the transmitter along the direct path (section 6,
rule 9); 0 for a transmitter in the open. Shadowing and fading (section 13) are added to
`link_loss_db` after the blend.

## 4. Arrays, errors and logging

- Model functions accept scalars or numpy arrays and broadcast them against each other. They
  return numpy float64 arrays (0-dimensional for scalar input). Callers use `np.asarray` on the
  result if they need a plain float.
- An input that is physically impossible (negative distance, a height below zero for a transmitter)
  raises `ValueError` with a message naming the argument.
- An input that is possible but outside a model's validated range is **evaluated anyway and
  flagged**, never silently clamped. `TerrainLossResult.in_validity_range` is the pattern.
- No `print`. Use `logging.getLogger(__name__)`.
- No hidden state: no module-level caches that change results, no random numbers except from
  `rng.stream` (section 8).

## 5. Modules and owners

The signatures in each module are part of this contract; `tests/test_contract.py` checks them.
The docstrings give the meaning of each argument; this section adds only what a docstring cannot
hold. Every module came from uavrt_sim's `models/`, `maps/`, `io/` and `viz/`.

| Module | Owner | Status |
|---|---|---|
| `types.py`, `rng.py`, `scenario.py`, `blend.py`, `link.py` | coordinator | done |
| `geometry.py`, `terrain.py` | uavrt_sim task w1-1 | done |
| `tworay.py` | uavrt_sim task w1-2 | done |
| `terrain_model.py` | uavrt_sim tasks w1-3, w1-3b | done |
| `antenna.py` | uavrt_sim task w1-4 | done |
| `cover.py` | coordinator | done |
| `fading.py`, `Link.faded_power` | task rp1-1 | done (section 13) |
| `transmitter_pattern.py`, `LinkResult.pattern_db` | task rp3-1 | brief written (section 15) |
| `parameters.py` (every setting, its unit, default and where its value comes from) | task rp3-2, then the coordinator | brief written |
| `ui/` (`rf-prop ui`: set up a scenario, run it, watch progress) | task rp3-3 | brief written |
| `Link.received_power_batch`, shadowing covariance, `OutsideTerrainError` | task rp1-2; `workers` coordinator | done (section 14) |
| `maps/`, `io/signal_files.py` | uavrt_sim task w2-1; the file layout is the coordinator's | done |
| `viz/` | uavrt_sim task w2-3; `viz/basemap.py` task rp1-3 | done; needs `rf_prop[viz]` |
| `imagery.py` (imagery sources, tile download, resampling, hillshade) | task rp1-3 | done (section 7) |
| `cli.py` | coordinator | done: `rf-prop prefetch/volume/section/export/view/figures` |

**For projects built on rf_prop.** A project with its own scenario keys reads its YAML, takes
its keys out and passes the rest to `scenario.scenario_from_dict(d, path)`; its spec types may
subclass `TransmitterSpec`, `ReceiverSpec` and `ScenarioSpec` (frozen dataclasses), and `link`
and `maps` accept the subclasses. `maps.cli.main(argv, prog=..., scenario_loader=...)` and
`cli.main(argv, prog=..., commands=...)` let it reuse the commands with its own loader and name.


### `terrain.terrain_profile`

The profile runs from the transmitter (index 0) to the point on the ground below the platform (last index).
That order matters: the terrain model treats index 0 as the transmitter. Points are evenly
spaced: the path is cut into ceil(length / spacing_m) equal steps, so a step is never longer
than requested. A profile needs two distinct end points, so the caller must not ask for one when
the platform is straight above the transmitter.

### `tworay.two_ray`

Ray geometry uses the image method over a flat plane at the transmitter's ground height. The amplitude
gain callables take **the elevation angle of the ray's direction as seen from that antenna**:

- At the transmitter, the direct ray points toward the platform (positive elevation) and the reflected ray
  points toward the reflection point (negative, equal to minus the grazing angle).
- At the platform, the direct ray points back toward the transmitter and the reflected ray toward the
  reflection point. Both are negative when the platform is above the transmitter.

They return field amplitude gain (the square root of the power gain), linear. None means
isotropic. The loss can be +inf (a gain of zero on both rays, or exact cancellation); callers must
accept that rather than treat it as an error.

### `antenna.antenna_axes_enu` and `antenna.gain_toward`

`antenna_axes_enu` returns the antenna frame's x, y and z axes as the columns of a 3x3 matrix in
ENU. `gain_toward` turns an ENU direction into theta and phi with that matrix and looks up the
pattern. For a vertical hanging antenna (+z straight down), a direction at elevation `e` has
theta = 90 + e degrees: the null of a dipole is straight below the platform.

### `terrain_model.terrain_loss`

One profile per call. Pass the site's `refractivity_lapse_n_units_per_km` and
`sea_level_refractivity_n_units` from `SiteSpec`; None uses the ITU's global reference values.
Values outside the range of the ITU maps (dN 24.5 to 79.9 N-units/km, N0 294.2 to 389.2 N-units)
raise `ValueError`. Always pass `location_pct=50` from simulator code, so the model's own
location variability is not added on top of the simulator's shadowing. `notes` must record the
inputs exactly as passed to the underlying implementation (after any unit conversion), so a
strange value can be reproduced against the reference code directly.

The reference implementation refuses some inputs, and the wrapper raises `ValueError` for them
rather than altering the reference: a terminal height below 1 m, a time percentage outside 1 to
50, and a profile with fewer than 5 points. Section 6 says how the link module avoids each.


## 6. The link module

`link.received_power` is where the pieces meet: it reads the scenario, builds the terrain
profile, calls both models, converts the receiving antenna's pattern into the amplitude-gain
callables for two-ray, blends, and applies EIRP, polarization loss and cable loss. It returns a
`LinkResult` with every component, for the maps and the truth log. For many evaluations at one
site, build one `link.Link(scenario)` and call its `received_power(transmitter, platform, attitude)`: the
elevation data is opened once. `platform` is the platform's reported position, with `amsl_m`; the
antenna sits `receiver.antenna.height_below_platform_m` below it.

Rules it follows (decided 2026-12-06, from the wave 1 reports):

1. **A transmitter below 1 m.** The terrain model is evaluated with the transmitter at 1 m, then corrected to the
   real height with the two-ray model's height gain at the same platform position and ground:
   `L_far(h_tag) = L_far(1 m) + L_tworay(h_tag) - L_tworay(1 m)`. The same approach as ITU-R
   P.1546-6 Annex 5 section 9, extended below its 1 m limit. Known limitation, to be stated in
   the paper: the two-ray model leaves out the surface wave, which holds the field up very close
   to the ground, so this probably overstates the loss of a transmitter a few centimeters up.
2. **Polarization at the transmitter** for the ground reflection comes from the transmitter's `polarization` in
   the scenario. Transmitters lying on the ground (UAV-RT's tags at Cumbria) are `horizontal`. The mismatch with the
   platform's vertical antenna is the separate `polarization_loss_max_db`. This is a simplification
   (section 9, gap 5).
3. **Clutter on the path is off by default** (decided 2026-12-07, from the validation report).
   The site's `clutter` goes on the terrain model's profile only with
   `propagation.path_clutter: true`. With it on, a 15 m forest layer at Graythwaite made P.1812
   predict 20 to 40 dB too little signal; the platform above mostly sees the transmitter over a clear path,
   and the cover at the transmitter is rule 9's. When it is on, a profile point whose height comes from a
   source with `surface: surface` (GLO-30) gets clutter height 0, because the surface already
   includes the trees and buildings (ITU-R P.1812-8 section 3.2.2).
4. **When not to call the terrain model.** Not where the blend weight is 0 (inside
   `blend_start_m`), and never with the platform straight above the transmitter. Where it is called, the
   profile spacing is 10 m (`link.PROFILE_SPACING_M`), whatever the elevation source, reduced if
   needed to give at least 5 points. (Until December 2026 it was the coarsest source's
   resolution, which undersampled 1 m lidar; report of task w2-1.)
5. **Infinite loss** from the two-ray model passes through as a received power of -inf dBm.
6. **The near model's ground plane follows the slope.** The plane passes through the transmitter's ground
   point and is tilted, along the path, to the least-squares slope of the terrain profile between
   transmitter and platform (a line through the transmitter's ground point fitted to the profile, profile spacing as
   in rule 4). Tag and platform heights and their separation are measured in that plane's frame, and
   each ray's elevation angle is converted back to a world angle for the receiving antenna's gain.
   The slope used is in `notes["near_plane_slope_deg"]`, positive uphill toward the platform. Within
   1 m of straight overhead the plane is level. If the platform is still below the tilted plane (a
   ridge or hollow the fit misses), it is placed at height 0 and `notes` says so. Before
   December 2026 the plane was level, which put up to 60% of platform positions within 250 m below
   it on sloping ground at 10 m above the ground (report of task w2-1).
7. **Polarization loss** is `polarization_loss_max_db`, applied in full, until the path-dependent
   version in phase 5.
8. **Ideal patterns have exact nulls.** With the half-wave dipole hanging straight down, the gain
   straight below the platform is -inf dBi, so the received power with the platform directly over the
   transmitter is -inf dBm. Maps and viewers must show such points as blank, not as an error. A real
   antenna on its coax fills the null in; the NEC model (phase 5) will show how much.
9. **Cover at the transmitter** (decided 2026-12-07). A transmitter's `cover` in the scenario describes the
   vegetation over it: `canopy_height_m`, and optionally `extent_m` (how far it reaches from the
   transmitter; none for extensive woodland), `specific_attenuation_db_per_m` and `max_attenuation_db`.
   The loss is ITU-R P.833-10 equation (1), `A_m [1 - exp(-d gamma / A_m)]`, with d the length of
   the direct path from the transmitter to the receiving antenna inside the cover: it leaves through the top
   after `(canopy_height_m - height_agl_m) / sin(e)` or the side after `extent_m / cos(e)`, e
   being the elevation of the platform seen from the transmitter. So the loss is largest at low angles and
   saturates at `A_m`. Defaults: gamma 0.04 dB/m (P.833-10 Table 1, 105.9 MHz, horizontal) and
   `A_m = 1.37 f^0.42` dB, f in MHz (P.833-10 equation (2), St. Petersburg forest-parks,
   105.9 to 2117.5 MHz). Fitted on the Cumbria surveys (task w2-6, 2026-12-07), no cover improved
   the fit or survived the test on the range line, and the defaults made it worse. So a transmitter gets a
   `cover` only where a measurement at that site supports one; otherwise none, and the level of
   any cover loss is treated as part of the uncertainty in the transmitter's EIRP. The
   loss applies to the whole received signal, both rays and both models alike
   (`cover.py`, `LinkResult.tx_cover_loss_db`). The older per-transmitter `clutter` key is read
   but used by no model.

## 7. File formats

### Scenario and site files

YAML. Loaded by `scenario.load_scenario` and `scenario.load_site`, which reject unknown keys.
`tests/data/scenarios/` and `tests/data/sites/` show every key. A scenario names its site
file by a path relative to itself.

A scenario's keys: `name`, `seed`, `site`, `transmitters` (a list, each with `id`, `lat_deg`,
`lon_deg`, `height_agl_m`, `frequency_hz`, `eirp_dbm`, and optionally `polarization`,
`polarization_loss_max_db`, `cover`), `receiver` (`type`, `noise_floor_dbm_per_hz`,
`cable_loss_db`, `antenna: {pattern, mount, height_below_platform_m}`), and optionally
`propagation` and `fading`. In uavrt_sim's scenarios the list is called `tags` and carries pulse
and timing keys, and the antenna's drop is `height_below_drone_m`; its loader converts.

**Large data lives outside the repository**, in one shared data folder (`scenario.data_dir()`):
`$RF_PROP_DATA` if set, else `$UAVRT_SIM_DATA` (its name before the split), else
`~/rf_prop_data`, unless only `~/uavrt_sim_data` exists, in which case that. Each site has `data_dir()/<site name>/`
(`SiteSpec.data_folder`) for its lidar files and cached downloads, so every checkout and worktree
uses one copy. A `file` elevation source's `path` is relative to that folder and may be a glob
pattern (`ea_lidar_dtm_1m/*.tif`), because national lidar comes as tiles. Files are taken in
order of path; files on one grid are mosaicked, the first file's posts winning where they
overlap; files off that grid are looked up in turn. Match the extension exactly (`*.tif`, not
`*.tif*`, which would also match sidecar files). A site may also give its
median refractivity from the ITU-R P.1812 maps (`refractivity:` in the site file); without it the
ITU's global reference values apply.

**Elevation data is chosen per run.** A site lists every elevation dataset available for it
(`elevation_sources`: Copernicus GLO-30, national lidar files and so on, each with its height
datum and whether it is a surface or bare-earth model) and a `default_elevation` priority order.
A scenario may choose its own order with `propagation.elevation`, and code can do the same with
`scenario.with_elevation(scenario, names)`, for example to compare GLO-30 (what ground stations
commonly show) against lidar. `scenario.elevation_order(scenario)` gives the order in effect. Each
point takes its height from the first chosen source that covers it, and terrain profiles record
which source each point came from.

A transmitter may have a `cover` (section 6, rule 9), for example
`cover: {canopy_height_m: 15, extent_m: 30}`; `propagation.path_clutter` (true or false, default
false) puts the site's clutter on the terrain model's path (rule 3).

The `fading` section is read by `fading.py` (section 13, which defines its keys).

**Imagery is optional and per site** (added 2026-12-17, task rp1-3). A site may list
`imagery_sources`, background pictures for the viewer only; nothing computed depends on them. Each
has `name`, `type`, `license` and `attribution` (shown on every page that uses it), and by type:
`xyz_tiles` (`url` with `{z}`, `{x}`, `{y}` and optionally `{api_key}`; `max_zoom`; `api_key_env`,
the name of an environment variable holding the key) or `file` (`path` in the site's data folder,
a georeferenced GeoTIFF, glob allowed). Tiles are downloaded for the site's bounds plus the
same margin as elevation (about 1 km). An API key is read from the environment at download time and
is never written to a file, a log, a cache path or a page. Only sources whose license allows keeping
copies offline belong here (LINZ Basemaps, CC BY 4.0, does; Google's and Esri's imagery do not). A
hillshade drawn from the site's own elevation data is always available and needs no entry.

### Antenna pattern CSV

For tabulated patterns, including NEC output in a later wave:

```
# frequency_hz: 173.3e6
# source: NEC-2 model of the PHW 150C on 4.6 m of RG-316, file phw150c.nec, 2027-01-10
theta_deg,phi_deg,gain_dbi
0,0,-40.1
0,5,-40.1
...
```

- Lines starting with `#` are metadata or comments. `frequency_hz` and `source` are required.
- One header row, then a full grid: every theta from 0 to 180 inclusive with every phi from 0 up
  to but not including 360, both evenly spaced. Any order.
- Gain is total power gain (both polarizations) in dBi, in the antenna frame of section 2.
  `-inf` marks an exact null and is allowed; NaN and +inf are not.
- **Converting from NEC.** NEC models are usually drawn with +z up. A whip hanging along NEC's -z,
  with NEC's +x toward the platform's nose, converts to this frame with theta -> 180 - theta and
  phi -> 360 - phi (for the hanging mount, phi runs clockwise seen from above, like a compass
  azimuth). A pattern that varies with phi comes out mirrored without the second step.

### Signal volume and section files

The hand-off between computing signal (`rf_prop/maps/`) and viewing it (`rf_prop/viz/`). Defined in code by `rf_prop/io/signal_files.py`, whose `validate_volume`
and `validate_section` are the authority; `synthetic_volume` and `synthetic_section` make files
with made-up values for building a viewer before real ones exist.

- **Words:** schema version 1 (`signal_volume/1`, `signal_section/1`, in the attribute
  `uavrt_sim_schema`) is unchanged from uavrt_sim, so its names still say `tag` for the
  transmitter (the `tag` dimension, `tag_lat_deg`, `tag_id` and so on) and "drone" for the
  platform. A later schema version renames them; until then, read `tag` as transmitter.
- **Format:** NetCDF-4, CF-1.8 conventions, written with xarray's `h5netcdf` engine. ParaView,
  QGIS and Panoply open these directly.
- **Volume:** `received_power_dbm(transmitter, height_agl, north, east)`, the median received power at
  the receiver input, on levels of constant receiving-antenna height above the ground below it
  (`height_agl_m`; terrain following, as surveys fly). Or, with `levels = "altitude_amsl"` in the
  file's attributes (added 2026-12-17, task rp1-3; absent means `height_agl`),
  `received_power_dbm(transmitter, altitude_amsl, north, east)` on levels of constant
  receiving-antenna altitude above sea level (`altitude_amsl_m`, EGM2008), as a flight at one
  altitude flies. Those levels are the asked-for heights above a reference: by default the highest
  ground anywhere on the volume's grid, over all transmitters, so every level clears the terrain
  everywhere; or a reference altitude given explicitly (a take-off point's ground, say). The
  reference is stored (`reference_amsl_m`, and `height_reference`: `"highest_ground"` or
  `"given"`). A point where a level would put the antenna below its ground plus 1 m is NaN.
  Such a file also has `height_above_reference_m` on the `altitude_amsl` dimension (the heights
  asked for) and the attribute `points_below_ground_clearance` (how many points were left NaN);
  its GeoTIFFs are named by altitude to 0.1 m (`kiwi-1_149.2m_amsl.tif`). The "highest ground on
  the grid" is over the points inside some transmitter's square, the points computed.
  The schema stays `signal_volume/1`; readers must look at `levels`. Grid positions are `east_m` and `north_m`
  from the site reference point, with `lat_deg` and `lon_deg` for each. `ground_amsl_m` is stored,
  so views above the transmitter or above sea level are derived by interpolating each column within the
  computed band, never extrapolated. Optional per-point components: `near_loss_db`,
  `far_loss_db`, `blend_weight`, `rx_gain_direct_dbi`.
- **Section:** the same quantities along one line, `(height_agl, along)` or
  `(altitude_amsl, along)` as for the volume (the reference there is the highest ground on the line), plus the terrain profile
  under it (`ground_amsl_m`, `clutter_height_m`, `elevation_source_index`), for cross-sections
  that show why a curve looks as it does.
- **Attributes on both:** the scenario and site files' full text, the code version, the creation
  time, the elevation sources used, the noise floor, the site reference point. A file alone is
  enough to tell what made it.
- **Where runs go:** `data_dir()/runs/<scenario name>/<UTC time>/`, outside the repository.
- **Attitude:** volumes and sections are computed with the platform level, heading north, unless the
  file's attributes say otherwise.

## 8. Random numbers

Every random draw comes from `rng.stream(seed, name)` with the scenario's seed. `fading.py` (section 13) draws from `shadowing` and `fast_fading`, and `transmitter_pattern.py` (section 15) from `tx_pattern/<transmitter id>`; `noise` is reserved for a
project's receiver noise. Projects built on rf_prop must not use these names for anything else:

| Name | Used for |
|---|---|
| `noise` | Receiver noise samples |
| `shadowing` | Slow, position-correlated variation |
| `fast_fading` | Rician fading |
| `tx_pattern/<transmitter id>` | That transmitter's direction pattern (section 15); one stream per transmitter, so adding or reordering transmitters changes no other's draws |

A project adds its own names in its own contract. A stream is shared by all transmitters;
components that need one draw per transmitter take them in the scenario's transmitter order.

## 9. Known gaps in this contract

These are open. A task that runs into one says so in its report rather than deciding it.

1. **Tag height below the terrain models' range.** Decided 2026-12-06: section 6, rule 1.
   Remaining gap: no surface wave, so very low transmitters are probably predicted too weak.
2. **The far model's antenna gain** uses only the direct line-of-sight direction, although the
   real signal arrives from several directions. Probably small with a broad pattern; to be
   checked once `link.py` exists.
3. Moved to uavrt_sim (heights in real pulse logs).
4. **Surface or bare-earth elevation.** Copernicus GLO-30 is a surface model, which reports the
   canopy top in forest. Profiles built from it put a forest transmitter on top of the trees and
   double-count clutter. Sites list bare-earth lidar first where it exists; elsewhere, task w1-1
   reports the size of the effect and the alternatives, and until the coordinator decides, results
   for forested sites without lidar should be treated with suspicion. Measured by task w1-1: at
   Ponui, GLO-30 is more than 10 m above the lidar ground on 12% of land points. Ponui has LINZ
   lidar for the whole island; Cumbria's Environment Agency lidar is being fetched.
5. **Polarization is a per-transmitter label, not a vector.** A horizontal whip radiates differently
   polarized fields in different directions (along its axis and across it), and the platform's
   antenna picks up only part of each. Section 6 rule 2 is the first-order version. A vector
   treatment (the transmitter's dipole direction, the ray directions and the receiving antenna's axis) is the
   proper one, for a later phase. Evidence (task w2-6): at 60 to 83 degrees above Cumbria tag B,
   the platform heard it 11 dB more strongly from the north than from the south, which no
   elevation-only model can give; the whip's orientation or shielding on one side are the
   candidates.
6. **Clutter right at the transmitter** does not reach ITU-R P.1812 (its equation 1d adds clutter only
   at intermediate points). Decided 2026-12-07: a loss of its own, ITU-R P.833-10's terminal in
   vegetation, along the direct path (section 6, rule 9). Closed; the values are open until
   fitted.
7. **Refractivity** (the air's bending of radio waves) uses the ITU's global reference values
   everywhere. Per-site values change the loss by up to 2 dB on deeply shadowed paths at Ponui and
   much less elsewhere (task w1-3). Decided 2026-12-06: site settings, passed by the link module
   (task w1-3b). Closed.
8. **Validated range: 500 m.** Recorded 2026-12-18 by Michael and the coordinator. Within 500 m
   of ground distance (two-ray alone, then the blend), the median matches the field data to about
   2 dB with the platform 30 to 120 m up (Cumbria surveys, found tags). Beyond 500 m, where P.1812
   is used alone, the model predicts too little signal: 9 to 10 dB for Cumbria tag A at 0.5 to 1 km
   (two-ray alone was within about 3 dB there), a few dB for tag B, 7 to 17 dB at 1.7 to 2.2 km if
   the tags' power was unchanged, and it falls off faster than measured at 2.7 to 6.3 km (Don
   Gagne's test collar: about 30 dB per decade against two-ray's 40). The sign of the gradient is
   right at every range; its size is too large beyond 500 m. Uses that need only the direction of
   increasing signal (path planning) can use the model beyond 500 m; uses that need levels or the
   slope (detection-range planning, estimating range or transmitter power) should treat results
   beyond 500 m as pessimistic and unvalidated. Evidence: task rp2-1's report and its coordinator's
   review, uavrt_sim's task w5-1. Open: the far-model study in the plan.
## 10. Dependencies

`numpy`, `pyyaml`, `pyproj`, `rasterio`, `xarray`, `h5netcdf`, `h5py` and Py1812 (pinned to a
reviewed commit). The viewer and figures need the optional `viz` packages, `plotly` and
`matplotlib`. A task may add only the packages its brief pre-approves; any other package: ask
first.

## 11. Tests

- Each module's tests live in `tests/test_<module>.py`, written by the module's owner.
- Tests that need the internet are marked `@pytest.mark.network`. Tests against published
  reference data are marked `@pytest.mark.reference`.
- Reference data goes in `tests/data/<module>/`, with a `SOURCE.md` saying where it came from,
  its license, and the date it was downloaded.
- `python -m pytest -m "not network"` must pass offline, on a fresh checkout, at all times.

## 12. Versions

uavrt_sim pins rf_prop to a release tag (`vMAJOR.MINOR.PATCH`). Anything this contract or
`tests/test_contract.py` names is the public interface: a change that breaks it needs a new
major version, and a coordinated change in uavrt_sim. Results that change for the same inputs
are noted in the release notes even when no name changes, because uavrt_sim's validation report
is checked against them.

## 13. Fading and shadowing

Decided 2026-12-16 by Michael and the coordinator. The validation report found that the model's
median is right to within a few dB but single pulses scatter by 5.4 to 7.3 dB (as a normal
distribution would, by the median absolute deviation) with a heavy low tail: 10 to 18% of pulses
are more than 10 dB off, mostly weaker. That scatter has a fast part and a slow part, and this
section defines both. The module, `fading.py`, is task rp1-1's; its signatures below become part of
`tests/test_contract.py` when it is merged.

**What it adds.** Two random losses, each a function of the platform's position alone, never of
time. A platform that hovers sees a constant value; one that returns to a spot sees the same value
again, as in the field. Nothing is drawn per pulse.

- **Fast fading** is the variation over about a wavelength (2 m at 150 MHz) caused by the
  signal arriving along several paths. The model is Rician: a steady direct part plus scattered
  parts, with the K-factor `k_factor_db` giving the direct part's power over the scattered part's.
  K = -infinity (`-.inf` in YAML) is Rayleigh fading, with no direct part.
- **Shadowing** is the slow variation over tens of meters, from terrain and vegetation the median
  model leaves out. It is a Gaussian random field in dB with standard deviation
  `shadowing_sigma_db` and the exponential correlation `exp(-d / shadowing_corr_distance_m)` between
  two positions `d` apart horizontally (Gudmundson 1991).

**Signs and the median.** Both are losses in dB, positive meaning weaker (section 1), added to the
link loss after the blend (section 3). Each is shifted so that its median over positions is 0 dB.
Shadowing already is (zero mean, symmetric). For fast fading the loss is
`-10 log10(G) + 10 log10(G_median)`, with `G` the Rician power gain and `G_median` the median of `G`
for that K. So the median received power of sections 3 and 6 keeps its meaning, the offset fitted
per transmitter against it stays valid, and maps and signal volumes are unchanged.

**Fast fading construction.** The complex gain is
`h(x) = sqrt(K/(K+1)) + sqrt(1/(K+1)) s(x)`, `K = 10^(k_factor_db/10)`, with `G = |h|^2`. The
scattered part `s(x) = (1/sqrt(N)) sum_n exp(j (k_n . x + phi_n))` is a sum of `N` plane waves
(Clarke 1968; Jakes 1974, chapter 1) whose wave vectors have length `2 pi / wavelength` and
directions uniform on the sphere (scattering from all sides, because the platform changes height
as well as ground position). `x` is the platform's position in meters east, north and up from the
site reference point; `phi_n` is uniform on [0, 2 pi); `N` defaults to 64. For large `N`, `s` is a
unit-power complex Gaussian field and `G` follows the Rician distribution (Rice 1948). Two
positions `d` apart are correlated as `sin(2 pi d / wavelength) / (2 pi d / wavelength)`: zero at half a
wavelength and below 0.22 in size beyond it.

**Shadowing construction.** `x` is now east and north only, `N` defaults to 200, and the field is
`sigma sqrt(2/N) sum_n cos(k_n . x + phi_n)`, with `phi_n` uniform and each `k_n` a horizontal
wave vector with uniform direction and a length drawn from the exponential correlation's spectrum
(its two-dimensional Fourier transform, proportional to `(1 + k^2 d_c^2)^(-3/2)`, `d_c` the
correlation distance): `|k_n| = sqrt((1 - u)^(-2) - 1) / d_c`, `u` uniform on [0, 1). The coordinator
checked that formula on 2,000,000 draws: the average of `J0(|k| d)` matches `exp(-d / d_c)` to
within 0.003 at `d_c = 20` m and `d` from 2 to 80 m, and a 200-wave sum over 4,000 seeds
matches it to within 0.017 at 5, 20 and 40 m.

**Scenario keys.** The `fading` section (section 7) is now read:

```yaml
fading:
  enabled: true                   # default false; no section means no fading
  k_factor_db: 6                  # -.inf is Rayleigh
  shadowing_sigma_db: 5
  shadowing_corr_distance_m: 20
  fast_fading_waves: 64           # optional (N above)
  shadowing_waves: 200            # optional
```

With `enabled: true` the three physical values are required and have no defaults: any default would
be a guess, and the values come from fitting (uavrt_sim fits them to its validation residuals;
projects sweep them). Unknown keys are rejected, as elsewhere. One setting serves every transmitter
of a scenario, but each transmitter gets its own independent field.

**Random streams.** Fast fading draws from stream `fast_fading` and shadowing from `shadowing`
(section 8), at scenario build time, in the scenario's transmitter order, with a fixed number of
draws per transmitter (`N` directions and `N` phases for fast fading; `N` lengths, directions and
phases for shadowing). So adding a transmitter at the end of the list changes nobody else's field,
and the same seed gives the same fields on any machine. After construction the fields are plain
functions of position.

**Interface** (task rp1-1):

```python
fading.FadingField(scenario: ScenarioSpec)
    .enabled -> bool
    .shadowing_db(transmitter_id: str, lat_deg, lon_deg) -> np.ndarray
    .fast_fading_db(transmitter_id: str, lat_deg, lon_deg, amsl_m) -> np.ndarray
link.Link.faded_power(transmitter, platform, attitude) -> LinkResult
```

Arguments broadcast as in section 4. `faded_power` calls `received_power` and fills two new
`LinkResult` fields, `shadowing_db` and `fading_db` (both 0.0 when fading is not enabled).
`received_power_dbm` stays the median, so the maps and signal volumes need no change; the
property `LinkResult.faded_power_dbm` is `received_power_dbm - shadowing_db - fading_db`. The
position used is the platform's reported position, not the antenna's. A median of `-inf` dBm
(section 6, rule 8) stays `-inf`. `Link.received_power`'s signature does not change.

**What the task must check** (and say in its report what it did not):

1. The fast-fading power over many positions follows the Rician distribution for several K (a
   Kolmogorov-Smirnov test against the noncentral chi-square), including K = -infinity, and its
   median loss is 0 dB.
2. Its correlation with distance follows `sin(x)/x` above, and shadowing's follows the exponential,
   both within the tolerances stated in the report, over many seeds.
3. Shadowing's standard deviation matches `shadowing_sigma_db`, and its median is 0 dB.
4. The same seed gives identical fields; a different seed differs; adding a transmitter at the end
   leaves the others unchanged.
5. With fading not enabled, every existing result is bit-for-bit what it was.

**Not in this section.** The tag's own direction-dependent loss (about 10 dB for tag B, section 9
gap 5); any dependence of shadowing on platform height, range or line of sight (shadowing is the
same at every height over a spot, which is a simplification); the swing of a hanging antenna;
change over time (moving foliage, an animal moving); correlation between different transmitters'
shadowing. If the fit in uavrt_sim finds that no Rician K and shadowing reproduce the heavy low tail,
it says so and proposes a change here; it does not add terms of its own.

**References.** R. H. Clarke, "A statistical theory of mobile-radio reception," Bell System
Technical Journal 47(6), 1968. W. C. Jakes (ed.), Microwave Mobile Communications, Wiley, 1974.
S. O. Rice, "Statistical properties of a sine wave plus random noise," Bell System Technical
Journal 27(1), 1948. M. Gudmundson, "Correlation model for shadow fading in mobile radio systems,"
Electronics Letters 27(23), 1991.

## 14. Batched link, shadowing covariance and edge cases

Decided 2026-12-16 at the request of the localization project, which depends on rf_prop (pinned) to
estimate where a transmitter is from the power received at known platform positions. It evaluates
many candidate transmitter positions, so speed and a few edge cases matter to it. Built by task rp1-2
and merged 2026-12-16 (release 0.2.0). Nothing here changes any existing result.

**Batched call.** Many transmitter positions against many platform positions in one call:

```python
Link.received_power_batch(transmitter, tx_lat_deg, tx_lon_deg, platform_lat_deg, platform_lon_deg,
                          platform_amsl_m, attitude=None, *, null_floor_dbm=None, outside="raise",
                          workers=None) -> BatchResult
Link.close() -> None        # ends the batch's worker processes; a Link is also a context manager
```

- `transmitter` is a `TransmitterSpec` that supplies everything but position (height, frequency,
  EIRP, polarization, cover, id); its own position is ignored. `tx_lat_deg` and `tx_lon_deg` are
  1-D arrays of length N (the candidate positions); `platform_lat_deg`, `platform_lon_deg` and
  `platform_amsl_m` are 1-D arrays of length M. `attitude` is None (level, heading north, as the
  maps assume), one `Attitude` for every platform position, or a sequence of M.
- `BatchResult` has one float64 array of shape (N, M) for each numeric `LinkResult` field (same
  names; `far_in_validity_range` as bool), plus `valid`, a bool array (N, M), and `at_floor`, a bool
  array (N, M). Element (i, j) is what `received_power` returns for transmitter position i and
  platform position j, to within 1e-6 dB (reordered arithmetic may differ in the last digits; it
  must not differ otherwise). It does not return `notes`.
- **Speed.** Elevation data is opened once; terrain at each transmitter and platform point is
  sampled once and reused; the near model is evaluated for all pairs at once; the far model, which
  needs a terrain profile for each pair, only where the blend weight is above 0. The localization
  project's target is 100 by 100 transmitter positions against one platform position in well under
  a second. The coordinator measured one `received_power` call at 0.6 ms near and about 2 ms far on
  a small synthetic site, so a loop would take 6 to 20 s. Whether the target can be met depends on
  how many pairs lie beyond the blend's start. The task measures and reports. It adds no
  approximation: a faster far model that changes numbers (coarser profiles, a table interpolated in
  distance and height) is a decision for the coordinator and Michael, made from the task's timings.
- Fading is not in the batch (the project uses `shadowing_covariance_db2` below instead).
- **Worker processes** (added 2026-12-16 at Michael's request, after rp1-2's timings). `workers`
  None or 1 computes in the calling process. With k > 1 the N transmitter positions are split into
  chunks computed by k worker processes, each holding its own `Link` for the scenario (it opens the
  elevation data again, or uses the `dem` the `Link` was given, which must then be picklable). The
  pool starts on the first call with k > 1, about as slowly as building a `Link`, and stays with
  the `Link`, reused while k is the same; `Link.close()` ends it, and `with Link(...) as lk:` closes
  it on leaving. Workers are started by "spawn", the same on macOS, Linux and Windows, so a script
  must make the call under `if __name__ == "__main__":`. The masks (`valid`, `at_floor`,
  `far_in_validity_range`) and the errors, types and messages, are exactly those of
  `workers=None`; the numbers agree within the 1e-6 above (tests find at most about 1e-13: the
  geometry is computed on shorter arrays, which can move the last digit). Only transmitter
  positions are split, so a call with one transmitter position runs in one process. Speed scales
  with cores: rp1-2 measured 100 by 100 against one platform at 0.43 to 0.51 s on 8 workers where
  one process took 2.3 s; the coordinator measured 2 workers halving a 2 km grid (5.6 to 2.8 s).

**A floor at the dipole's null.** Section 6, rule 8 stands: `received_power` still returns `-inf`
dBm straight under an ideal dipole. In the batch only, `null_floor_dbm` (default None, meaning no
floor) replaces any `received_power_dbm` below it, including `-inf`, with the floor, and sets
`at_floor` there. Components keep their true values. A real antenna fills the null in, so a finite
floor is closer to what a receiver measures, but its level is the caller's choice.

**Outside the terrain data.** A new exception, `terrain.OutsideTerrainError`, a subclass of
`ValueError` (so existing handlers still catch it), is raised wherever a position is not covered by
any chosen elevation source, with the count of such positions and the first one in its message.
`received_power` raises it. In the batch, `outside="raise"` (default) raises it; `outside="mask"`
returns NaN in every float field of the uncovered pairs and `valid` False there.

**Shadowing covariance.** The covariance between the shadowing losses at any set of platform
positions, for one transmitter, is the ensemble covariance of section 13's field (the average over
seeds, which is what its construction targets):

```python
fading.shadowing_correlation(corr_distance_m, lat_deg, lon_deg) -> np.ndarray          # (P, P)
fading.shadowing_covariance_db2(sigma_db, corr_distance_m, lat_deg, lon_deg) -> np.ndarray  # (P, P)
FadingField.shadowing_covariance_db2(lat_deg, lon_deg) -> np.ndarray                   # from its settings
```

`lat_deg` and `lon_deg` are 1-D arrays of length P. Element (i, j) of the correlation is
`exp(-d_ij / corr_distance_m)`, `d_ij` the horizontal geodesic distance in meters (section 2); the
covariance is that times `sigma_db**2`, in dB squared. Positions at different heights over one spot
have correlation 1 (shadowing ignores height). Different transmitters' shadowing is independent, so
their cross-covariance is 0. One seed's single field has a sample covariance that scatters around
this (rp1-1's report, item 4); the function gives the model's, not a realization's. The matrix is
symmetric and positive semidefinite.

**Small changes.** `k_factor_db: .inf` is allowed and means no scattered part, so fast fading is
exactly 0 dB (section 13 did not define it); with it, shadowing can be used alone. `rf_prop.__version__`
reports the installed package's version.

**Releases.** The tag for a release goes on a commit whose `pyproject.toml` version matches it;
`CHANGELOG.md` lists, for every release, what changed and whether any result changed for the same
inputs.

## 15. Transmitter pattern

Decided 2026-12-21 by Michael and the coordinator. A transmitter near the ground is not isotropic:
rock, roots, an animal's body and the lie of its whip make it stronger in some directions than
others. Cumbria tag B was heard about 10 dB more strongly from the north than from the south at 60
to 83 degrees elevation, and task rp2-1 found that a two-harmonic fit to it on two flights predicted
the third (59 to 83% of the variance). The pattern is fixed while the transmitter stays put and
differs for every placement, so it is drawn at random per transmitter, like fading. The module is
task rp3-1's.

**What it adds.** One more loss, `pattern_db`, a function of the direction from the transmitter to
the platform, added to the link loss after the blend with shadowing and fading (section 3):

```
pattern_db = - w(e) * sum over m = 1..M of  a_m * cos(m * (az - phi_m))
```

`az` is the azimuth from the transmitter toward the platform, in degrees clockwise from true north;
`e` is the platform's elevation above the transmitter's horizon (the horizontal plane through the
transmitter), in degrees. Both are taken toward the receiving antenna, the direction the signal
travels (for a hanging antenna, a few meters below the platform; task rp3-1). `M` is the number of
harmonics, `a_m` (dB, at least 0) and `phi_m` (degrees) each harmonic's amplitude and the direction
of its strongest signal. It has no constant term, so its average over azimuth is 0 dB and the
transmitter's EIRP keeps its meaning as the azimuth average.

**Smoothness.** A sum of at most four harmonics varies at most four cycles per turn, and its
steepest change is at most `sum m * a_m` dB per radian. The limit is physical: a radiator of
radius `a` has a pattern with about `k a = 2 pi a / wavelength` significant harmonics (Harrington
1960); the whip and what sits within about a meter of it, at 1.7 to 2 m wavelengths, support two to
four. Larger structures are terrain, which the median model already handles.

**Elevation weight.** Azimuth is undefined straight overhead, so the term must fade out there to
stay continuous. `w(e)` is 1 for `e` inside the band `[elevation_low_deg, elevation_high_deg]`
and falls to 0 outside it over `taper_deg`, as `cos^2` of the angle into the taper scaled to 90
degrees at its end. Defaults: band 0 to 80 degrees, taper 10 degrees, so the term is full up to
80 degrees and gone at 90. `elevation_high_deg + taper_deg` may not exceed 90. Below the band
(a platform below the transmitter) it tapers the same way. Which elevations the term really acts at
is not known. The evidence (task rp2-1, step 5) puts tag B's term above 60 degrees and small below
it. The default band of 0 to 80 degrees is a choice, not what tag B showed; a setting like Cumbria's
tag B is a band of about 55 to 85 degrees with the taper (`elevation_high_deg: 80`, `taper_deg: 10`
reaches 90; for 85, use `taper_deg: 5`). That is why the band is a setting.

**Scenario keys.** A scenario-level section, read by `transmitter_pattern.py`. Its `enabled` is the
one switch for every transmitter's pattern:

```yaml
transmitter_pattern:
  enabled: true            # default false; no section means no pattern for any transmitter
  peak_to_peak_db: 10      # each drawn pattern's range over azimuth, w = 1; see below
  harmonics: 2             # optional, 1 to 4, default 2
  elevation_low_deg: 0     # optional
  elevation_high_deg: 80   # optional
  taper_deg: 10            # optional
```

A transmitter may override any of these for itself with a `pattern` block (added 2026-12-21 at
uavrt_sim's request: Cumbria tag B showed about 10 dB and tag A nothing fittable, and sweeps vary it
per transmitter), and may give a measured pattern that replaces the drawn one:

```yaml
transmitters:
  - id: A
    pattern: {enabled: false}            # no pattern for this transmitter
  - id: B
    pattern:
      peak_to_peak_db: 10
      elevation_low_deg: 55
      elevation_high_deg: 80
      measured:                           # optional; replaces the drawn pattern
        - {order: 1, amplitude_db: 5.0, strongest_azimuth_deg: 16}
```

A transmitter's `pattern` keys are `enabled` (default true), `peak_to_peak_db`, `harmonics`,
`elevation_low_deg`, `elevation_high_deg`, `taper_deg` and `measured` (a list of `{order,
amplitude_db, strongest_azimuth_deg}`, orders 1 to 4, each at most once). With the section enabled,
each transmitter whose pattern is on needs a `peak_to_peak_db` from its own block or the section,
or a `measured` list; otherwise loading fails with the transmitter's id. A transmitter's `pattern`
does nothing while the section is off. Unknown keys are rejected, as elsewhere. No value is
fitted: the size is for the user or project to set or sweep (tag B: about 10 dB at steep angles;
one tag).

**Random draw.** Each transmitter draws from its own stream, `tx_pattern/<transmitter id>`
(section 8), at scenario build time, so adding, removing or reordering transmitters never changes
another transmitter's pattern (uavrt_sim's rule, its contract section 8, gap 9). Each takes a fixed
number of draws whatever `harmonics` is: four complex coefficients `c_m = x_m + j y_m` with `x_m,
y_m` standard normal. The first `M` give `a_m` proportional to `|c_m|` and `phi_m = arg(c_m)` (as a
compass direction, degrees), and all `a_m` are then scaled by one factor so the pattern's range over
azimuth (with `w = 1`, computed on a 0.25-degree grid) equals `peak_to_peak_db`. So every drawn
pattern has exactly the set size, the split between harmonics and their directions are random, and
changing `harmonics` or `peak_to_peak_db` keeps a transmitter's directions. A transmitter with a
`measured` pattern uses it and draws nothing.

**Interface** (task rp3-1):

```python
transmitter_pattern.TransmitterPattern(scenario: ScenarioSpec)
    .enabled -> bool
    .harmonics(transmitter_id: str) -> list[tuple[int, float, float]]   # (order, amplitude_db, strongest_azimuth_deg); [] when off
    .pattern_db(transmitter_id: str, azimuth_deg, elevation_deg) -> np.ndarray
```

`Link.faded_power` fills a new `LinkResult` field `pattern_db`, always present, 0.0 when the
pattern is off for that transmitter (as `shadowing_db` and `fading_db` are; uavrt_sim logs it per
pulse as `pattern_db`), and
`LinkResult.faded_power_dbm` becomes `received_power_dbm - shadowing_db - fading_db - pattern_db`.
`received_power_dbm` stays the median, so `received_power`, the batch and every existing output are
unchanged. The batch gets the same field when it is asked for faded power (task rp3-1 says how, in
its report, if the batch has no such option yet).

**Maps.** Volumes and sections keep drawing the median. Task rp3-3 adds an option to include the
smooth random terms, shadowing and the transmitter pattern, never fast fading (it varies over a
meter, far below any map's spacing); such a file says so in its attribute `random_terms` (a list
of names; absent or empty means the median).

**What the task must check:** the formula against a hand computation; zero mean over azimuth;
exact peak-to-peak for drawn patterns; the slope bound; continuity and the taper at the band edges
and at 90 degrees; same seed same patterns, a different seed different ones; adding, removing or
reordering transmitters leaves every other transmitter's pattern unchanged; changing `harmonics` or
`peak_to_peak_db` keeps a transmitter's directions; per-transmitter overrides and `enabled: false`;
`measured` reproduced exactly; with the section absent or disabled, every existing result bit for
bit.

**Not in this section.** Polarization as a vector (section 9, gap 5), a pattern that changes with
time (an animal moving), and any dependence on distance.

**Reference.** R. F. Harrington, "Effect of antenna size on gain, bandwidth, and efficiency,"
Journal of Research of the National Bureau of Standards 64D(1), 1960.
