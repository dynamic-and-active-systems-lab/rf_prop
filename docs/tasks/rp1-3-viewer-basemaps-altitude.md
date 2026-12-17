---
description: "Task rp1-3: volumes and sections at constant altitude above sea level, and a background map (hillshade, aerial imagery) in the viewer's map and 3D views"
---

You are task rp1-3 (task id `rp1-3-viewer-basemaps-altitude`) in `~/Developer/rf_prop`. Before anything
else, make your own worktree and branch, `rp1-3-viewer-basemaps-altitude`, as `CLAUDE.md` describes
under "Your branch and folder", and work only there. Then read these, in order:

1. `CLAUDE.md`: how this repository is worked on, and the rules every task follows.
2. `docs/INTERFACES.md`, section 7 ("Scenario and site files", above all the new paragraph on
   imagery, and "Signal volume and section files", above all the new `altitude_amsl` levels), then
   sections 1 to 4.
3. `rf_prop/maps/` (volume, section, prefetch, export, the command), `rf_prop/viz/` (the viewer:
   `page.py`, `core.py`, `viewer.html`, `viewer.js`, `viewer.css`), `rf_prop/io/signal_files.py`,
   `rf_prop/scenario.py` (how sites and their elevation sources are read) and their tests.
4. `~/Developer/uavrt/docs/WRITING_RULES.md`, for your report and docstrings.

## What this task is

Michael Shafer (the PI) uses the viewer to look at where a drone could hear a tag at a field site.
Two things stop it being useful for planning:

- **No landmarks.** The map shows colors over blank ground, so he cannot tell which ridge, track or
  clearing a spot is. He wants a background map under the signal, in the map view and draped on the
  terrain in the 3D view.
- **Heights follow the ground.** Volumes are computed at fixed heights above the ground below the
  drone. He wants the option of fixed altitudes above sea level, set from the highest ground on the
  map, so every point is computed for the same altitude, as a drone flying one altitude sees it. The
  viewer's "above sea level" view today only interpolates within the band each column was computed in,
  so it is blank wherever the ground is low.

Section 7 of the contract decides both designs; you implement them. If something in it is wrong or
unclear, say so under "For the coordinator" and implement it as written.

**You own** (besides your report, `docs/reports/rp1-3-viewer-basemaps-altitude.md`): everything under
`rf_prop/maps/` and `rf_prop/viz/`, `rf_prop/io/signal_files.py`, a new `rf_prop/imagery.py`,
`rf_prop/scenario.py` only to read `imagery_sources` into the site (a new `ImagerySource` and a new
`SiteSpec` field with an empty default, so every existing site file still loads), the test site files
in `tests/data/sites/` (to add imagery entries), and the tests `tests/test_maps_*.py`,
`tests/test_viz_*.py`, `tests/test_signal_files.py`, `tests/test_scenario.py` and a new
`tests/test_imagery.py`. Everything else is read-only, including `tests/test_contract.py` and
`rf_prop/link.py`.

**Pre-approved packages:** none beyond `pyproject.toml`'s (Pillow, if not there already, may be added
to the `viz` extra only; say so). Ask under "For the coordinator" for anything else.

## Do

1. **Altitude levels.** `volume` and `section` get `--heights-above ground|highest` (default
   `ground`, today's behavior, unchanged bit for bit) and `--reference-amsl-m` (implies a given
   reference). With `highest`, each requested height becomes an altitude above the highest ground
   on the grid (over all transmitters' squares) or on the line; the file follows section 7
   (`levels`, `altitude_amsl_m`, `reference_amsl_m`, `height_reference`). Points below their ground
   plus 1 m are NaN. The link is called with the platform at the level's altitude plus the antenna's
   drop, as for ground-following levels. Add the same as keyword arguments to the Python functions.
   `validate_volume` and `validate_section` accept both kinds and reject a file that mixes them.
2. **The viewer reads both kinds.** For an altitude file the height control lists the altitudes
   (with the height above the reference beside each), and the "above the ground" and "above the
   transmitter" views are derived by interpolating within the computed altitudes, the mirror of what
   it does now. `export` writes GeoTIFFs and KMZ for both kinds, naming the level in the file name.
3. **Imagery sources.** In `rf_prop/imagery.py`: read `imagery_sources` (section 7); `prefetch`
   downloads the tiles of each `xyz_tiles` source that cover the site's bounds, at the zoom nearest
   1 m per pixel (capped by `max_zoom`), into the site's data folder, and checks them offline as it
   does elevation. A key comes only from the environment variable the source names; check that no
   key reaches a cache path, a log line, a file attribute or a page (a test). A `file` source is read
   as it is. Then a function that resamples a source onto a square around a point at a set
   resolution, in the volume's local frame, returning an RGB image and its attribution.
4. **Hillshade.** From the site's elevation sources in the scenario's order, at a set resolution
   (default 2 m), with a stated sun direction and elevation and the formula's source cited. Always
   available, offline.
5. **In the viewer.** `view` gets `--basemap` (one of the site's imagery source names, `hillshade`,
   or `none`; default the first imagery source with data in the cache, else `hillshade`) and
   `--basemap-resolution-m` (default 2). The page embeds the background for each transmitter's square
   as a compressed image (state the page size for a 2 km square), still with no network request
   (the page's content security policy stays as it is). In the map view: the background under the
   signal colors, with an opacity slider for the colors and a switch among the backgrounds embedded
   (embed both hillshade and imagery when imagery exists). In the 3D view: the background draped on the
   terrain surface, at a resolution you choose and state (Plotly's surface takes per-vertex colors,
   not a texture, so this is a mesh finer than the volume grid). The attribution of any imagery shown
   is always visible on the page.
6. **The sites.** Add an `xyz_tiles` entry for the LINZ Basemaps aerial imagery to the test Ponui
   site, with `api_key_env: LINZ_BASEMAPS_API_KEY`, CC BY 4.0 and LINZ's attribution text (find their
   current requirements on linz.govt.nz and cite the page). Tests must not need the network or a key:
   use small fixture tiles. If a key is in your environment you may run one real download and say so;
   if not, say that the real download was not tried.
7. **Defaults stay put.** Existing volumes and sections, and everything computed with the defaults,
   must not change: say how you checked (for example a file made before and after, compared).

## Done when

`volume --heights-above highest` and `section` the same make altitude files that `view` and `export`
read; `view` shows a hillshade (and imagery where available) under the signal in the map and 3D views
with no network; no key is ever stored; the offline tests pass; and the report gives the page sizes,
the 3D drape's resolution, what was checked by eye in a browser (with screenshots in the report's
folder, `docs/reports/rp1-3-viewer-basemaps-altitude/`), and what was not.

## Report

Write `docs/reports/rp1-3-viewer-basemaps-altitude.md`, then commit, push and open a draft pull request as
`CLAUDE.md` describes under "Finishing".

## Out of scope

The link model, fading, the batch, signal file schema 2 (the transmitter and platform renaming),
measured pulses as a point layer, and imagery from sources whose terms forbid keeping copies (Google,
Esri).
