# Changelog

What changed in each release, and whether any result changed for the same inputs. uavrt_sim's
validation against field data is checked against this code's output, so a changed result is always
listed. Dates are when the change reached `main`.

## Unreleased

- **Contract section 9, gap 8: the validated range is 500 m** (documentation only). Beyond 500 m the
  model predicts too little signal; the direction of the gradient is right, its size too large.
  Results changed for the same inputs: none.

## 0.4.0 (2026-12-18)

- **Constant-altitude volumes and sections** (contract section 7, task rp1-3): `volume` and
  `section` take `--heights-above highest` or `--reference-amsl-m`; the files carry
  `levels = "altitude_amsl"`, and `view`, `export` and `figures` read both kinds.
- **Background maps in the viewer** (task rp1-3): a 2 m hillshade from the site's elevation data,
  and imagery from a site's new `imagery_sources` (LINZ Basemaps aerial for Ponui, CC BY 4.0, key
  from `LINZ_BASEMAPS_API_KEY`, never stored), under the signal in the map view and draped in 3D;
  `view --basemap`, `--basemap-resolution-m`, `--site`. `prefetch` downloads the tiles for the
  site's bounds plus elevation's 1 km margin. Pillow joins the `viz` extra.
- Results changed for the same inputs: none (volume, section, GeoTIFF and KMZ made with the defaults
  before and after compared, task rp1-3).

## 0.3.0 (2026-12-16)

- **Worker processes for the batch** (contract section 14): `Link.received_power_batch(..., workers=k)`
  splits the transmitter positions over k processes kept by the `Link`; `Link.close()` and
  `with Link(...)` end them. Results changed for the same inputs: none with `workers=None` (the
  default). With workers, masks and errors are identical and numbers agree to about 1e-13 (tests
  in `tests/test_link_workers.py`).

## 0.2.0 (2026-12-16)

- **Fading and shadowing** (2026-12-16, contract section 13): `rf_prop.fading.FadingField`,
  `Link.faded_power`, and the `LinkResult` fields `shadowing_db`, `fading_db` and the property
  `faded_power_dbm`. Off unless a scenario's `fading` section sets `enabled: true`.
  Results changed for the same inputs: none (checked bit for bit on 300 positions, task rp1-1).
  New dependency: `scipy`.
- The example scenario's `fading` section now uses section 13's keys.
- **Batched link, shadowing covariance, edge cases** (2026-12-16, contract section 14, task rp1-2):
  `Link.received_power_batch` and `BatchResult` (N transmitter positions by M platform positions,
  same numbers as `received_power` to 1e-6 dB), `fading.shadowing_correlation` and
  `shadowing_covariance_db2`, an opt-in `null_floor_dbm`, `OutsideTerrainError` (a `ValueError`)
  with `outside="raise"` or `"mask"`, `k_factor_db: .inf` meaning no fast fading, and
  `rf_prop.__version__`. Results changed for the same inputs: none (`received_power` checked bit
  for bit on 300 pairs, task rp1-2).

## 0.1.0 (2026-12-15)

The split from uavrt_sim: generic names (transmitter, receiver, platform), `scenario_from_dict`, the
command hooks, the contract. The tag `v0.1.0` sits on a commit whose package version still read
`0.1.0.dev0`; any later commit and release reports its true version.
