# Task rp1-3: viewer background maps and constant-altitude volumes

**Result.** `rf-prop volume` and `rf-prop section` can now compute on levels of constant altitude
above sea level (`--heights-above highest`, or `--reference-amsl-m M`), and `view`, `export` and
`figures` read those files. The viewer draws a background under the signal: a 2 m hillshade from the
site's own elevation data (always available, offline) and, where a site lists imagery and its tiles
are on disk, that imagery, switchable on the page, with an opacity slider for the signal colors and
the imagery's attribution always shown. The 3D view drapes the background on the ground as a mesh
with vertices 10 m apart for a 2 km square. Pages still make no network request. Nothing computed
with the defaults changed: files made before and after the change are identical (checked below).
The offline tests pass: 670, up from 628.

The real LINZ download was **not tried**: no `LINZ_BASEMAPS_API_KEY` was in my environment. Imagery
was checked with fixture tiles in the tests and, by eye, with a stand-in picture (below).

## What was built

### Altitude levels (contract section 7, "Signal volume and section files")

- `compute_volume` and `compute_section` (in `rf_prop/maps/volume.py`) take two new keyword-only
  arguments, `heights_above="ground"` (the default, today's terrain-following levels) or `"highest"`,
  and `reference_amsl_m=None`. A reference given implies altitude levels, whatever `heights_above`
  says. The commands have the matching options `--heights-above ground|highest` and
  `--reference-amsl-m`.
- With altitude levels, each requested height becomes an altitude above the **reference**: the
  highest ground on the grid inside any transmitter's square (for a section, on its line), or the
  altitude given. The link is called with the platform at the level's altitude plus the antenna's
  drop below the platform. A point whose level is less than 1 m above its ground is NaN and the link
  is not called there.
- The file follows section 7: attribute `levels = "altitude_amsl"`, dimension `altitude_amsl`,
  coordinate `altitude_amsl_m`, attributes `reference_amsl_m` and `height_reference`
  (`"highest_ground"` or `"given"`). It also carries two things the contract does not name: a second
  coordinate on the same dimension, `height_above_reference_m` (the heights asked for), and the
  attribute `points_below_ground_clearance` (how many points were left NaN for being under the
  ground plus 1 m). Files on ground-following levels get no new attribute, so they are unchanged.
- `validate_volume` and `validate_section` (in `rf_prop/io/signal_files.py`) accept both kinds and
  reject a file that mixes them (a `levels` attribute naming one kind with the other kind's dimension
  or coordinate present), an unknown `levels` value, and an altitude file without a finite
  `reference_amsl_m` or a valid `height_reference`. `synthetic_volume` and `synthetic_section` take
  `levels=` and `reference_amsl_m=` to make altitude files for testing viewers.
- `export` names altitude levels in the file names to 0.1 m (`kiwi-1_149.2m_amsl.tif`), since the
  reference is the measured highest ground and is not a round number; ground-following names are as
  before (`kiwi-1_60m_agl.tif`). `--height-m` picks an altitude level by its altitude (to 0.05 m)
  or by its height above the reference. The KMZ names each layer, for example "149.2 m above sea
  level (20 m above the highest ground)".

### The viewer reads both kinds

The file's own levels are its "native" height reference: "above the ground below the drone" for a
terrain-following file, "above sea level" for an altitude file. The native view shows stored levels;
the other views interpolate each column linearly in dB between the two stored levels that bracket the
wanted height, blank outside them and blank where a bracketing level is NaN (an altitude level under
the ground). For an altitude file the height control lists the altitudes with the height above the
reference beside each (screenshot 3), and "above the ground" is now a derived view (screenshot 4).
The Python side (`rf_prop/viz/core.py`) and the page's script do the same arithmetic; the figures
command also handles altitude files.

### Imagery sources and the hillshade (`rf_prop/imagery.py`, new)

- `scenario.load_site` reads `imagery_sources` into a new `ImagerySource` and a new `SiteSpec` field,
  `imagery_sources`, defaulting to empty, so every existing site file loads. It checks each entry:
  known type, required keys, `{z}`, `{x}`, `{y}` in the address, `max_zoom` from 0 to 24, a key
  variable if and only if the address has `{api_key}`, unique names, and none named `hillshade` or
  `none` (the viewer's own choices).
- `prefetch` fetches the tiles of each `xyz_tiles` source that cover the site's bounds at the zoom
  whose ground resolution is nearest 1 m per pixel, capped by `max_zoom` (zoom 17 at Ponui, 0.95 m
  per pixel; ground resolution from Schwartz, "Bing Maps Tile System", Microsoft), into
  `<site data folder>/imagery/<source name>/<z>/<x>/<y>.<ext>`. Tiles already on disk are not
  fetched again; a tile the server answers 404 for gets an empty marker file so it is not asked for
  again. Then it reads each source back with the network blocked, as it does elevation. A source
  whose key variable is not set is skipped with a message and the elevation prefetch still runs.
- **The key.** It is read from the environment at download time and only put into the request's
  address. Cache paths are built from the source's name and the tile numbers. Logged addresses show
  `***` in its place. A failed request raises an error worded without the key, raised outside the
  `except` clause so the original error (whose address holds the key) is neither its cause nor its
  context. `tests/test_imagery.py` (`test_the_key_is_never_stored_logged_or_shown`) checks that the
  key was used in every request and appears in no path or file under the data folder, no log record,
  no printed line and no error; `tests/test_viz_page.py` checks a page built with that imagery does
  not contain it.
- A `file` source is read as it is (GeoTIFF, any projection, glob allowed; the first file wins
  where files overlap).
- `imagery.resample` puts a source onto a square around a point in the volume's local frame at a set
  resolution, by bilinear reprojection (`rasterio.warp.reproject`) from Web Mercator (or the file's
  projection) to the orthographic projection whose x and y are the volume's east and north
  (`maps.volume.orthographic_proj4`). It returns an RGB picture, where it is valid, and the source's
  attribution and license.
- `imagery.hillshade` draws shaded relief from the site's elevation sources in the volume's elevation
  order, at 2 m by default: Horn's slopes and the Lambertian brightness (B. K. P. Horn, "Hill shading
  and the reflectance map", Proceedings of the IEEE 69(1), 1981; GDAL `gdaldem` documentation), sun
  at azimuth 315 degrees (north-west), 45 degrees above the horizon. The viewer's older relief, from
  the volume's 25 m ground grid, now calls the same function (identical arithmetic).

### In the viewer (`rf_prop/viz/basemap.py`, new, and the page)

- `view` has `--basemap NAME` (an imagery source, `hillshade` or `none`; default the first imagery
  source with tiles or files on disk, else `hillshade`), `--basemap-resolution-m` (default 2), and,
  beyond the brief, `--site FILE`: a site file to use instead of the copy inside the volume, for
  volumes made before their site listed imagery. A named imagery source with nothing on disk, or an
  unknown name, stops with a message (exit code 2).
- For each transmitter's square the page embeds the hillshade and, when there is imagery, the
  imagery too, as lossy WebP pictures (quality 80, transparent where there is no data) in `data:`
  addresses, which the page's existing content security policy already allows (`img-src data:`).
  The policy is unchanged and a test compares it to the old one word for word.
- Map view: the background is drawn under the signal as Plotly layout images. A "Background" menu
  switches among the embedded ones, the old relief from the volume's ground, and none; a slider sets
  the signal colors' opacity (default 78%, the old fixed value).
- 3D view: the background colors a Plotly `mesh3d` with one color per vertex, over the volume's
  grid, vertices at least 10 m apart and at most 250 a side (10 m for a 2 km square, 198 by 198
  vertices), the ground at each vertex from the site's elevation data. Lighting is flat so the
  picture's own colors show.
- The attribution of the background shown sits in a strip under every tab while that background is
  selected, and in "About this file" (screenshots 6 to 8).

### Page sizes, one transmitter, 2 km square, 25 m grid, 5 levels (measured)

| Page | Size |
|---|---|
| Built by the code before this task | 5.11 MB |
| `--basemap none` | 5.12 MB |
| hillshade only (the default without imagery) | 5.60 MB |
| hillshade and the stand-in imagery | 5.80 MB |

Of the 0.49 MB a hillshade adds, the 2 m picture (1000 by 1000 pixels) is 79 kB (105 kB as base64);
the 3D mesh's ground heights are 209 kB and its colors 157 kB, as base64. Each further background
adds its picture plus another 157 kB of mesh colors. Real LINZ aerial imagery will compress worse than
a hillshade; I did not measure it (no key). Most of every page is plotly.js itself (about 4.6 MB).

## The sites

The test Ponui site (`tests/data/sites/ponui/site.yaml`) lists LINZ Basemaps aerial imagery:
address `https://basemaps.linz.govt.nz/v1/tiles/aerial/WebMercatorQuad/{z}/{x}/{y}.webp?api={api_key}`,
`max_zoom: 22`, `api_key_env: LINZ_BASEMAPS_API_KEY`, license CC BY 4.0, attribution
"LINZ CC BY 4.0 © Imagery Basemap contributors" with LINZ's data-attribution page address. Sources:

- LINZ Basemaps technical documentation, https://basemaps.linz.govt.nz/docs/user-guide/technical-documentation/
  (read 2026-12-17): the basemaps are under Creative Commons 4.0 International; "Your product must
  always visibly show attribution and link to the LINZ Basemap custom attribution data and copyright
  text"; formats WebP (recommended), PNG, JPEG, AVIF; the aerial basemap's Web Mercator zoom levels
  0 to 22; developer keys from basemaps@linz.govt.nz, standard keys renewed every 90 days.
- LINZ's own Leaflet example, which gives the tile address and the credit line used here:
  github.com/linz/basemaps, `docs/examples/index.leaflet.xyz.3857.html`, commit 7bc78cd (2026-08-05).

LINZ's attribution page itself (linz.govt.nz, "Attribution requirements" for Basemaps) refused
automated reading (HTTP 403), so I could not confirm its current wording; the credit line is LINZ's
own from the example above. Someone should read that page in a browser before this goes to others.
I found nothing on caching or keeping tiles offline in the pages I could read; CC BY 4.0 allows
keeping copies, as section 7 says.

## How it was checked

- **Defaults unchanged.** With the code before the task (Michael's `main` checkout) and after, I made
  the same files: the synthetic volume and section, and a Ponui volume (1 km square, 100 m grid,
  20 and 60 m) and section with its GeoTIFF and KMZ export, all with the default settings. Compared
  by a script: every variable's values, every variable's attribute names, every file attribute other
  than the creation time, code version, scenario path and site text (the site file now lists
  imagery), the GeoTIFF pixels, transform, projection, metadata keys and band descriptions, and every
  file inside the KMZ (its KML with the code version and time stripped). No difference. The test
  `test_volume_points_equal_direct_link_calls` and the other existing tests pass unchanged.
- **Altitude levels**, `tests/test_maps_volume.py`: the reference equals the highest ground inside
  the squares; altitudes equal reference plus heights; NaN exactly where a level is under the ground
  plus 1 m, and the count of those points; values elsewhere equal single link calls with the
  platform at the altitude plus the drop; parallel equals serial; the section's reference is the
  highest ground on its line; argument checks; validation rejects mixed files; export names, metadata
  and level selection; the commands end to end.
- **Viewer arithmetic**, `tests/test_viz_columns.py` and `tests/test_viz_js.py`: on an altitude file
  with power linear in altitude, the "above the ground" view reproduces the line exactly inside each
  column's valid levels and is blank outside; the page's script agrees with the Python on 200 random
  columns with NaN levels, at 1,800 heights (run under node).
- **Imagery**, `tests/test_imagery.py`, no network and no key: a stand-in tile server draws fixture
  tiles whose color is a gradient of their Web Mercator pixel position, so a resampled picture is
  checked against where its pixels really are: every pixel within one color step (about 11 m), and
  the mean error, which measures a shift once the rounding averages out over 40,000 pixels, is 0.01
  of a step, about 0.1 m (the test allows 0.5 m); a GeoTIFF in WGS84 checks the file path within one
  color step (about 5.6 m in that test); zoom choice, tile ranges, a missing tile asked for once, a
  missing key, the key checks above; the hillshade of a plane equals the Lambert cosine exactly, and
  from a site's elevation data to within 2 gray levels, invalid past the data's edge.
- **Pages**, `tests/test_viz_page.py`: altitude volume and sections; a page from a computed volume on
  the test site with the fixture tiles holds the hillshade and the imagery, starts on the imagery,
  places the picture on the transmitter's square, decodes north up, carries mesh colors for each
  background, has the old content security policy and no `http` address outside its scripts, and
  holds the key variable's name but not the key; `--basemap hillshade`, `none`, an unknown name and
  imagery not yet fetched; `--site`.

### Checked by eye in Chrome (screenshots in `docs/reports/rp1-3-viewer-basemaps-altitude/`)

Pages served from `127.0.0.1` (the extension does not open `file:` pages), built from Ponui volumes
computed for this report with lidar first (2 km square, 25 m grid, heights 20, 40, 60, 90, 120 m).

1. `1-map-hillshade-ground-levels.jpg`: the 2 m hillshade under the signal at 35% opacity; the
   volume's 20 m ground contours follow its ridges and gullies.
2. `2-3d-hillshade-drape.jpg`: the hillshade draped on the 3D ground, with a power surface.
3. `3-map-altitude-levels.jpg`: an altitude file (highest ground 129.2 m): the level list with heights
   above the highest ground.
4. `4-altitude-file-viewed-above-ground.jpg`: the same file viewed at 135 m above the ground, blank
   where that height leaves the computed altitudes (the low ground near the sea).
5. `5-altitude-file-slices.jpg`: vertical slices of the altitude file: the band of levels from 149 to
   249 m, the derived height as a dashed line.
6. `6-map-standin-imagery-attribution.jpg`: the stand-in imagery (below) under the signal at 30%,
   the attribution strip under the map.
7. `7-3d-standin-imagery-drape.jpg`: the stand-in imagery draped in 3D, attribution strip shown.
8. `8-altitude-section.jpg`: a section on altitude levels; the drone path is flat at its altitude.

The stand-in imagery is a `file` source I drew for this check: a color relief of two LINZ lidar
tiles (BA33_10000_0503 and 0504), written as a GeoTIFF in their own projection (NZTM, EPSG:2193).
Its color bands line up with the volume's ground contours, which come from the same lidar through a
different path, so the reprojection is right to within what the eye sees at that scale (a few
meters). It is labeled "STAND-IN" on the page and lives only in my scratch folder. The browser's
network log on reload listed only the page itself and its `data:` pictures; the console had no errors.

**Not checked by eye:** real LINZ aerial imagery; several transmitters (overlapping squares); the
difference view and measured pulses over a background; browsers other than Chrome.

## Open

- The real LINZ download (no key). With a key: `export LINZ_BASEMAPS_API_KEY=...`, then
  `rf-prop prefetch tests/data/scenarios/example-ponui.yaml`, then `rf-prop view` on any Ponui volume.
- Tiles are fetched for the site's bounds, as the brief says. A transmitter's square can reach past
  them: the example Ponui transmitter's 2 km square runs about 230 m west of the bounds, where the
  page will show no imagery. Elevation is read with a 1 km margin; imagery could be too.
- The 3D mesh is one grid over the whole volume; with transmitters far apart it is coarser than 10 m
  (at most 250 vertices a side).

## For the coordinator

- **Branch base.** Your contract commit for this task (e84f23e, section 7 and this brief) was on
  local `main` but not on `origin/main` when I started, so this branch starts from local `main`.
  Once you push `main`, the pull request shows only this task's changes.
- **Contract additions to consider for section 7:** the coordinate `height_above_reference_m` and the
  attribute `points_below_ground_clearance` in altitude files; altitude GeoTIFF names to 0.1 m.
- **"The highest ground anywhere on the volume's grid"**: I took the grid points inside some
  transmitter's square, since points outside every square are not computed. Same thing for one
  transmitter; with several far apart the union grid has uncomputed corners that this ignores.
- **Section 5's module table** does not list `rf_prop/imagery.py` (new, top level) or
  `rf_prop/viz/basemap.py`.
- **A private call.** The hillshade needs ground heights with NaN where no source covers a point;
  `terrain.Dem.elevation_amsl_m` raises instead, so `imagery.ground_or_nan` calls `Dem._lookup`.
  A public method in `terrain.py` returning NaN for uncovered points would remove that.
- **Dependency:** Pillow added to the `viz` extra only (pre-approved), to encode WebP; matplotlib
  already required it.
- **Not touched**, but worth an entry: README and CHANGELOG (the new options and the Ponui imagery).
- **Same inputs, same numbers:** no result changes for the same inputs (checked as above).
