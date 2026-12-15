# rf_prop

The radio propagation model split out of
[uavrt_sim](https://github.com/dynamic-and-active-systems-lab/uavrt_sim) on 2026-12-15, so other
projects can use it without the UAV-RT parts. It computes the median received power from a
transmitter near the ground to a receiver in the air, over real terrain:

- a two-ray near model over a ground plane tilted to the local slope (ITU-R P.527 ground
  constants, ITU-R P.528 two-ray sum);
- ITU-R P.1812-8 as the far model, through Py1812 (the ITU's reference code in Python);
- a smooth blend between the two by distance;
- receiving antenna patterns and mounting (hanging or fixed to the airframe);
- vegetation loss at the transmitter (ITU-R P.833);
- terrain from lidar or Copernicus GLO-30, with download, caching and offline use;
- signal volumes and cross-sections as NetCDF files, GeoTIFF and KMZ export, and an offline
  browser viewer (`pip install 'rf_prop[viz]'`).

The history of every file here comes from uavrt_sim. The design, the validation against field
data and the reports of the tasks that built each part are still there, in `DESIGN.md`,
`docs/reports/` and `validation/`.

## Install

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e '.[test]'
python -m pytest -m "not network"
```

Large terrain data lives in `$RF_PROP_DATA`, or in `~/uavrt_sim_data` where that already exists (`rf_prop.scenario.data_dir`). The contract is `docs/INTERFACES.md`; how to work here is `CLAUDE.md`.
