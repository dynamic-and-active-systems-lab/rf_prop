# Report: task rp3-2, the parameter list

Every setting that a scenario or site file can hold is now in one list, `rf_prop/parameters.py`:
79 settings, each with its meaning, unit, default, limits and where its value comes from. The new
command `rf-prop params` prints it as tables, and `rf-prop params --json` prints all of it for the
setup page (task rp3-3). Tests compare the list with what the loaders accept, so a setting added
to a loader and not to the list fails a test. ("The loaders" are the code that reads scenario and
site files. "The contract" is `docs/INTERFACES.md`.)

**One existing test now fails, and the fix is not mine to make.** The brief asks for a new
command in `rf_prop/cli.py`'s command table, and `test_cli_dispatches_known_commands` in
`tests/test_contract.py` asserts that the table holds exactly the six old commands. The offline
tests give 811 passed and that 1 failed. Adding `"params"` to the test's set fixes it: I tried
that on a copy outside the repository, and the contract tests all passed. Following the batch's
rule, I stopped there and pushed; the rest of the task is complete.

Where the values come from: 48 are the user's to set, 19 were chosen by the project, 6 come from a
published standard, 3 were fitted to field data, and 3 are unknown. The three unknowns are the
polarization mismatch loss and the size of the transmitter pattern (for the whole scenario and
for one transmitter).

No model, loader or default changed, and nothing that computes reads the list, so no result
changes for the same inputs.

## What I did

- **`rf_prop/parameters.py`** (new).
  - `PARAMETERS` has one entry per setting, with the fields the brief lists. A setting is
    identified by its file and its path together, because both files have a `name`. In a path,
    `[]` stands for each item of a list: `transmitters[].cover.canopy_height_m`.
  - `SECTIONS` has one entry for each of the 17 groups of keys in the files (`receiver`, `fading`,
    `transmitters[]` and so on). It says whether a file must have the section and which on/off
    settings must be on for it to matter. The cover, ground constants, refractivity and picture
    sections have no on/off setting: they count when present.
  - `parameter(path, file)` and `section(path, file)` look one up.
- **Fields beyond the brief**, which the page will need:
  - `advisory` names the limits the loaders do not enforce, and `limits_note` says what happens
    outside them.
  - `required_when` gives the condition for a setting that is required only sometimes.
  - `default_note` says what happens when a setting with no fixed default is left out.
  - `special_values` holds the two infinities the K-factor accepts, as text, because JSON has no
    infinity.
  - `has_effect` is false for a setting that changes no computed result.
- **`rf-prop params`**: `main` in the same file, and one line in `rf_prop/cli.py`'s table.
- **`tests/test_parameters.py`** (new, 77 tests, about 9 seconds).

The transmitter pattern's settings (contract section 15) are included, since this branch has task
rp3-1's work. None is left for the coordinator to add.

## How it was checked

All in `tests/test_parameters.py`, by loading files through the scenario loader, the fading reader
and the transmitter pattern reader, except where the table says otherwise.

| Claim | Check |
|---|---|
| The list and the loaders have the same keys | The loaders cannot list their keys, but they reject an unknown one with a message that names every allowed key. The test plants an unknown key in every section of a pair of files that use them all, reads the allowed keys from the messages, and requires the same set as the list |
| Defaults | Each setting is left out in turn and the loaded value compared with the list, in value and type. Computed defaults (the largest vegetation loss, a transmitter's own pattern values) are compared through the loss or pattern they give |
| Limits | Every number is tried just inside, at and just outside each limit. Enforced limits must be refused outside; advisory ones must be accepted. Where the list gives no limit, a value of a billion that way must load |
| Choices | Every choice loads, and the choices the loader names in its error are the ones listed. The ground type and the antenna pattern are marked advisory, because the loader accepts any text for them |
| Required or not | Each setting and optional section is removed in turn, and loading must fail or succeed as listed |
| What the models do outside the advisory limits | The models are called directly for frequency, location, time, refractivity, clutter height and ground constants |
| Settings that change nothing | The receiver's name, a transmitter's old clutter section and the site's clutter type are each changed; received power at three distances on a synthetic site stays identical. Changing the site's clutter height does change it |
| Units, sources, the two outputs | Units follow contract section 1's suffixes; every entry has a source and a detail; the table has one row per setting; the JSON has no infinities |

I also checked that the tests can fail. A script broke a copy of the package in nine ways, one at a
time (a new key in two loaders, three changed defaults, three changed limits, one wrong number in
the list). The tests caught all nine. That script is not in the repository.

The offline suite ran as three processes at once: 48, 76 and 687 passed, 1 failed, 5 left out
because they need the network. I checked that the three groups together held all 25 test files.

**Checked by reading only:** the words, the dates and the sources. The fitted fading values and
their 95% ranges were compared by eye with the report of task w4-1 in uavrt_sim. No test follows
that repository, so a new fit there needs an edit here.

## Settings whose source I was unsure of

- **Ground type:** `standard`, as the brief's example has it, because ITU-R P.527-6 fixes each
  type's electrical constants. Which type fits a site is the user's to say, and the site files
  here call theirs a guess.
- **Refractivity (two settings):** `standard`, because the ITU's maps fix the value at a place.
  Someone still has to look it up.
- **Polarization mismatch loss:** `unknown`. The examples use 10 dB and call it a guess, and I
  found no measurement in either repository.
- **Transmitter pattern size (two settings):** `unknown`. The suggested 10 dB is what one
  transmitter showed at steep angles.
- **Radiated power:** `user`, as the brief says. The Cumbria tags' values in task w5-1's report,
  -31.5 and -22.8 dBm, also absorb every loss left out, so I quote them and do not suggest them.
- **Noise floor:** `user`, with -158 dBm/Hz suggested. That is a measured median for one Airspy
  Mini at one site, and I give no range because no fit gave one.
- **Antenna pattern:** `chosen`. The formula is a textbook one, but using a half-wave dipole for
  the hanging whip was the project's decision.
- **Share of time, 50%:** `chosen`. I found the value but no recorded reason for it.
- **Blend distances:** `chosen`, with the date from the brief. I found no reason for 250 and 500 m
  in particular.

## For the coordinator

1. **`tests/test_contract.py`, `test_cli_dispatches_known_commands`:** add `"params"` to the set.
   Task rp3-3 will meet the same test when it adds its `ui` command.
2. **Values the loaders accept that they probably should not.** I tried each of these; all load:
   - "Not a number" (`.nan`) for radiated power, frequency, transmitter height, location share or
     canopy height.
   - A negative cable loss, polarization loss or clutter height. The first two add signal.
   - A frequency of 150, for someone who meant 150 MHz.
   - Any text as the ground type, or as the antenna pattern (a misspelled name is taken for a
     file). These fail only when a run starts.
   - Latitudes and longitudes beyond 90 and 180 degrees.
3. **The far model named `itm`** is accepted by the loader, but it is not built and a run with it
   stops. The page should not offer it, or the loader should refuse it.
4. **The site's clutter type changes nothing**, because the loader requires a height beside it and
   the far model uses the height. A transmitter's own clutter section is read by no model at all,
   as contract section 6, rule 9 says; it could go in the next major version.
5. **Contract section 1's table of units lacks three suffixes in use:** `_db_per_m` (vegetation
   loss), `_n_units` and `_n_units_per_km` (refractivity).
6. **What the contract could say about the list:** that `rf_prop/parameters.py` describes and the
   loaders decide; that a new setting needs an entry in the same change; and whether other
   projects may rely on `PARAMETERS`, `SECTIONS` and the JSON's field names. uavrt_sim's own tag
   settings are not in this list.
7. **Example fading values.** `example-ponui.yaml` has 6 dB, 5 dB and 20 m, marked there as
   placeholders. The fitted values are 0 dB, 3.6 dB and 80 m, so the page should start from the
   list's suggestions and not from that file.

## The output of `rf-prop params`

Every setting a scenario or site file can hold. "The contract" is rf_prop's `docs/INTERFACES.md`. `[]` stands for each item of a list. A required setting is required only when its section is present and on.

### Scenario (scenario file)

| Setting | Meaning | Unit | Default or suggested value | Source |
|---|---|---|---|---|
| `name` | Scenario name |  | required | user: Yours to set. |
| `seed` | Random seed |  | required | user: Yours to set; any whole number from zero up does. |
| `site` | Site file |  | required | user: Yours to set. |

### Transmitters (scenario file)

| Setting | Meaning | Unit | Default or suggested value | Source |
|---|---|---|---|---|
| `transmitters[].id` | Name |  | required | user: Yours to set. |
| `transmitters[].lat_deg` | Latitude | deg | required | user: Yours to set, from a measured or assumed position. |
| `transmitters[].lon_deg` | Longitude | deg | required | user: Yours to set, from a measured or assumed position. |
| `transmitters[].height_agl_m` | Height above ground | m | required | user: Yours to set. The Cumbria example uses 0.05 m, a guess for a tag lying on the ground. |
| `transmitters[].frequency_hz` | Frequency | Hz | required | user: Yours to set, from the transmitter. The limits are those of ITU-R P.1812-8, Table 1. |
| `transmitters[].eirp_dbm` | Radiated power (EIRP) | dBm | required | user: Yours to set. The examples' -20 dBm is a guess. Task w5-1 in uavrt_sim matched the two Cumbria tags with -31.5 and -22.8 dBm, values that also absorb every loss not modeled. |

### Polarization (scenario file)

| Setting | Meaning | Unit | Default or suggested value | Source |
|---|---|---|---|---|
| `transmitters[].polarization` | Polarization |  | vertical | user: Yours to set, from how the transmitter lies. One label for all directions is a simplification (contract section 9, gap 5). |
| `transmitters[].polarization_loss_max_db` | Polarization mismatch loss | dB | 0 | unknown: Never measured. The example files use 10 dB, a guess. It cannot be told apart from the transmitter's power in field data. |

### Cover over the transmitter (scenario file)

| Setting | Meaning | Unit | Default or suggested value | Source |
|---|---|---|---|---|
| `transmitters[].cover.canopy_height_m` | Height of the vegetation | m | required | user: Yours to set, from the site. Give a transmitter cover only where a measurement there supports it: at Cumbria no cover improved the fit (task w2-6 in uavrt_sim). |
| `transmitters[].cover.extent_m` | Reach of the vegetation | m | if left out: no limit, as in a wide forest | user: Yours to set, from the site. |
| `transmitters[].cover.specific_attenuation_db_per_m` | Loss per meter of vegetation | dB/m | 0.04 | standard: ITU-R P.833-10, Table 1: the entry for 105.9 MHz, horizontal polarization, the only one near these frequencies. Used as is, it made the Cumbria fit worse (task w2-6 in uavrt_sim). |
| `transmitters[].cover.max_attenuation_db` | Largest vegetation loss | dB | if left out: 1.37 f^0.42 dB, f in MHz: about 11 dB at 150 MHz | standard: ITU-R P.833-10, equation (2), the fit for parks in St. Petersburg. Used as is, it made the Cumbria fit worse (task w2-6 in uavrt_sim). |
| `transmitters[].clutter.clutter_class` | Clutter type (unused) |  | required | user: Yours to set, but it changes nothing (contract section 6, rule 9). |
| `transmitters[].clutter.height_m` | Clutter height (unused) | m | required | user: Yours to set, but it changes nothing (contract section 6, rule 9). |

### Receiver and antenna (scenario file)

| Setting | Meaning | Unit | Default or suggested value | Source |
|---|---|---|---|---|
| `receiver.type` | Receiver name |  | required | user: Yours to set. |
| `receiver.noise_floor_dbm_per_hz` | Noise floor | dBm/Hz | required; suggested -158 | user: Yours to set, from a measurement of your receiver where it will be used. |
| `receiver.cable_loss_db` | Cable loss | dB | 0 | user: Yours to set, from the cable's data sheet or a measurement. The examples' 1 dB for 4.6 m of RG-316 is a guess. |
| `receiver.antenna.pattern` | Antenna pattern |  | required; suggested half_wave_dipole | chosen: Chosen 2026-12-06 for the hanging whip, which with its cable acts roughly as a half-wave dipole. The formulas are textbook ones (Balanis, Antenna Theory, 4th edition). |
| `receiver.antenna.mount` | Antenna mount |  | required | user: Yours to set, from how the antenna is attached. |
| `receiver.antenna.height_below_platform_m` | Antenna distance below the platform | m | 0 | user: Yours to set, by measuring. The examples use 4.6 m, 15 ft of cable. |

### Propagation (scenario file)

| Setting | Meaning | Unit | Default or suggested value | Source |
|---|---|---|---|---|
| `propagation.elevation` | Elevation data to use |  | if left out: the site's default elevation order | user: Yours to set, for example to compare lidar against global data. |
| `propagation.terrain_model` | Far model |  | p1812 | standard: ITU-R P.1812-8 (p1812), which reproduces the ITU's 63 published examples (task w1-3 in uavrt_sim). The other name, itm, is accepted by the loader, but that model is not built and the run stops. |
| `propagation.blend_start_m` | Blend start | m | 250 | chosen: Chosen 2026-12-06, not fitted. How the two models should be joined is an open question, and results beyond 500 m are not validated (contract section 9, gap 8). |
| `propagation.blend_end_m` | Blend end | m | 500 | chosen: Chosen 2026-12-06, not fitted. How the two models should be joined is an open question, and results beyond 500 m are not validated (contract section 9, gap 8). |
| `propagation.location_pct` | Share of locations | % | 50 | chosen: Fixed at the median by the project so that variation is not counted twice (contract section 5). The limits are those of ITU-R P.1812-8, Table 1. |
| `propagation.time_pct` | Share of time | % | 50 | chosen: The project uses the median. The limits are those of ITU-R P.1812-8, Table 1. |
| `propagation.path_clutter` | Clutter on the path |  | false | chosen: Off since 2026-12-07: with a 15 m forest layer, the far model predicted 20 to 40 dB too little signal at Graythwaite (contract section 6, rule 3). |

### Fading and shadowing (scenario file)

| Setting | Meaning | Unit | Default or suggested value | Source |
|---|---|---|---|---|
| `fading.enabled` | Fading and shadowing on |  | false | chosen: Off by default, so results are the median unless asked otherwise (contract section 13). |
| `fading.k_factor_db` | Steady to scattered ratio (K-factor) | dB | required; suggested 0 (95% range -3 to 2) | fitted: Task w4-1 in uavrt_sim (2026-12-16): fitted to 3,019 pulses from three survey flights at Graythwaite, Cumbria. An upper bound, because the fit also absorbs direction effects and position errors. |
| `fading.shadowing_sigma_db` | Shadowing strength | dB | required; suggested 3.6 (95% range 2.9 to 4.4) | fitted: Task w4-1 in uavrt_sim (2026-12-16): fitted to 3,019 pulses from three survey flights at Graythwaite, Cumbria. An upper bound, because the fit also absorbs direction effects and position errors. |
| `fading.shadowing_corr_distance_m` | Shadowing distance | m | required; suggested 80 (95% range 28 to 160) | fitted: Task w4-1 in uavrt_sim (2026-12-16): fitted to 3,019 pulses from three survey flights at Graythwaite, Cumbria. An upper bound, because the fit also absorbs direction effects and position errors. This is the least certain of the three values. |
| `fading.fast_fading_waves` | Waves in the fast fading |  | 64 | chosen: Chosen 2026-12-16 (contract section 13): a numerical setting, not a physical one. |
| `fading.shadowing_waves` | Waves in the shadowing |  | 200 | chosen: Chosen 2026-12-16 (contract section 13): 200 waves matched the intended correlation within 0.017 when averaged over 4,000 seeds. |

### Transmitter pattern (scenario file)

| Setting | Meaning | Unit | Default or suggested value | Source |
|---|---|---|---|---|
| `transmitter_pattern.enabled` | Transmitter pattern on |  | false | chosen: Off by default, so results are the median unless asked otherwise (contract section 15). |
| `transmitter_pattern.peak_to_peak_db` | Strongest to weakest | dB | required when a transmitter's pattern is on and it has neither its own value nor a measured pattern; suggested 10 | unknown: Not fitted. The only evidence is one transmitter, Cumbria tag B, about 10 dB at steep angles (contract section 15); tag A showed nothing that could be fitted. |
| `transmitter_pattern.harmonics` | Detail of the pattern |  | 2 | chosen: Chosen 2026-12-21 (contract section 15). A radiator about a meter in size supports two to four at these frequencies (Harrington 1960). |
| `transmitter_pattern.elevation_low_deg` | Bottom of the elevation band | deg | 0 | chosen: Chosen 2026-12-21 (contract section 15), not fitted. The one transmitter with evidence, Cumbria tag B, showed the effect above 60 degrees and little below; a band of about 55 to 80 degrees would imitate it. |
| `transmitter_pattern.elevation_high_deg` | Top of the elevation band | deg | 80 | chosen: Chosen 2026-12-21 (contract section 15), not fitted. The one transmitter with evidence, Cumbria tag B, showed the effect above 60 degrees and little below; a band of about 55 to 80 degrees would imitate it. |
| `transmitter_pattern.taper_deg` | Fade-out outside the band | deg | 10 | chosen: Chosen 2026-12-21 (contract section 15), not fitted. |
| `transmitters[].pattern.enabled` | Pattern on, this transmitter |  | true | chosen: On by default, so the scenario's switch covers every transmitter (contract section 15). |
| `transmitters[].pattern.peak_to_peak_db` | Strongest to weakest, this transmitter | dB | required when this transmitter's pattern is on and there is neither a value for the whole scenario nor a measured pattern; if left out: the value given for the whole scenario; suggested 10 | unknown: Not fitted. The only evidence is Cumbria tag B, about 10 dB at steep angles (contract section 15). |
| `transmitters[].pattern.harmonics` | Detail of the pattern, this transmitter |  | if left out: the value given for the whole scenario | chosen: Chosen 2026-12-21 (contract section 15); a radiator about a meter in size supports two to four (Harrington 1960). |
| `transmitters[].pattern.elevation_low_deg` | Bottom of the elevation band, this transmitter | deg | if left out: the value given for the whole scenario | chosen: Chosen 2026-12-21 (contract section 15), not fitted. The one transmitter with evidence, Cumbria tag B, showed the effect above 60 degrees and little below; a band of about 55 to 80 degrees would imitate it. |
| `transmitters[].pattern.elevation_high_deg` | Top of the elevation band, this transmitter | deg | if left out: the value given for the whole scenario | chosen: Chosen 2026-12-21 (contract section 15), not fitted. The one transmitter with evidence, Cumbria tag B, showed the effect above 60 degrees and little below; a band of about 55 to 80 degrees would imitate it. |
| `transmitters[].pattern.taper_deg` | Fade-out outside the band, this transmitter | deg | if left out: the value given for the whole scenario | chosen: Chosen 2026-12-21 (contract section 15), not fitted. |
| `transmitters[].pattern.measured[].order` | Measured pattern: cycles per turn |  | required | user: Yours to set, from a measurement of this transmitter. |
| `transmitters[].pattern.measured[].amplitude_db` | Measured pattern: size | dB | required | user: Yours to set, from a measurement of this transmitter. |
| `transmitters[].pattern.measured[].strongest_azimuth_deg` | Measured pattern: strongest direction | deg | required | user: Yours to set, from a measurement of this transmitter. |

### Site and terrain (site file)

| Setting | Meaning | Unit | Default or suggested value | Source |
|---|---|---|---|---|
| `name` | Site name |  | required | user: Yours to set. |
| `reference.lat_deg` | Reference latitude | deg | required | user: Yours to set. |
| `reference.lon_deg` | Reference longitude | deg | required | user: Yours to set. |
| `bounds.south_deg` | South edge | deg | required | user: Yours to set. |
| `bounds.north_deg` | North edge | deg | required | user: Yours to set. |
| `bounds.west_deg` | West edge | deg | required | user: Yours to set. |
| `bounds.east_deg` | East edge | deg | required | user: Yours to set. |

### Elevation data (site file)

| Setting | Meaning | Unit | Default or suggested value | Source |
|---|---|---|---|---|
| `elevation_sources[].name` | Dataset name |  | required | user: Yours to set. |
| `elevation_sources[].type` | Dataset type |  | required | user: Yours to set. |
| `elevation_sources[].path` | Dataset files |  | required when the dataset type is file (and not allowed otherwise) | user: Yours to set. |
| `elevation_sources[].vertical_datum` | Height reference |  | required | user: Yours to set, from the dataset's documentation; Copernicus GLO-30 is egm2008. |
| `elevation_sources[].surface` | Surface or bare earth |  | required | user: Yours to set, from the dataset's documentation; Copernicus GLO-30 is a surface model. |
| `default_elevation` | Default elevation order |  | required | user: Yours to set. The project's practice is bare-earth lidar first and global data to fill the gaps (contract section 9, gap 4). |

### Ground and air (site file)

| Setting | Meaning | Unit | Default or suggested value | Source |
|---|---|---|---|---|
| `ground_type` | Ground type |  | required when the ground constants are not given (give one or the other, not both) | standard: The electrical constants for each type come from ITU-R P.527-6. Which type fits your site is yours to say; it is a guess at every site in this repository. |
| `ground.relative_permittivity` | Ground permittivity |  | required | user: Yours to set, from a measurement; otherwise use a ground type. |
| `ground.conductivity_s_per_m` | Ground conductivity | S/m | required | user: Yours to set, from a measurement; otherwise use a ground type. |
| `refractivity.lapse_n_units_per_km` | Refractivity change with height | N-units/km | required; with no refractivity section, the ITU's global reference, about 40.1 | standard: The ITU-R P.1812-8 map value at the site (called dN there), to be looked up per site. |
| `refractivity.sea_level_n_units` | Refractivity at sea level | N-units | required; with no refractivity section, the ITU's global reference, 315 | standard: The ITU-R P.1812-8 map value at the site (called N0 there), to be looked up per site. |

### Clutter on the path (site file)

| Setting | Meaning | Unit | Default or suggested value | Source |
|---|---|---|---|---|
| `clutter.clutter_class` | Clutter type |  | required | user: Yours to set, from the site. |
| `clutter.height_m` | Clutter height | m | required | user: Yours to set, from the site. ITU-R P.1812-8, Table 2, suggests 15 m for forest and 10 m for suburbs; the heights in this repository's site files are guesses. |

### Background pictures (site file)

| Setting | Meaning | Unit | Default or suggested value | Source |
|---|---|---|---|---|
| `imagery_sources[].name` | Picture name |  | required | user: Yours to set. |
| `imagery_sources[].type` | Picture type |  | required | user: Yours to set. |
| `imagery_sources[].license` | License |  | required | user: Yours to set, from the provider's terms. |
| `imagery_sources[].attribution` | Credit line |  | required | user: Yours to set, from the provider's terms. |
| `imagery_sources[].url` | Tile address |  | required when the picture type is xyz_tiles (and not allowed otherwise) | user: Yours to set, from the provider's documentation. |
| `imagery_sources[].max_zoom` | Finest zoom level |  | required when the picture type is xyz_tiles (and not allowed otherwise) | user: Yours to set, from the provider's documentation. |
| `imagery_sources[].api_key_env` | Name of the key's environment variable |  | required when the tile address contains {api_key} (and not allowed otherwise) | user: Yours to set. |
| `imagery_sources[].path` | Picture file |  | required when the picture type is file (and not allowed otherwise) | user: Yours to set. |
