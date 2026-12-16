# Plan

Owned by the coordinator. What rf_prop needs next, and where each piece stands. rf_prop was split
out of uavrt_sim on 2026-12-15; its history before that, and the reports of the tasks that built
each module (w1-1 to w2-6), are in uavrt_sim (`docs/PLAN.md`, `docs/reports/`). Open work that
spans both repositories is listed in uavrt_sim's `docs/HANDOFF.md`.

**Starting a task:** open Claude Code in `~/Developer/rf_prop` and type the task's short command,
or say `Do the task in docs/tasks/<task id>.md`. Task ids here start with `rp` (`rp1-1`), so they
never collide with uavrt_sim's (`w3-1`).

**Releases:** uavrt_sim pins a tag (contract section 12). After a merge that uavrt_sim needs,
Michael tags the merge commit (`git tag -a vX.Y.Z -m "..." && git push origin vX.Y.Z`; the
coordinator's cloud session cannot push tags), and the coordinator moves uavrt_sim's pin in a
pull request that reruns its validation.

## Released

| Version | Commit | What |
|---|---|---|
| v0.1.0 | 86a22de | The split: generic names (transmitter, receiver, platform), `scenario_from_dict`, the command hooks, the contract (rf_prop #1). The tag is on #1's merge, so the package reports `0.1.0.dev0`; `main` says `0.1.0` since #2. The next release, v0.1.1, brings the two back in line. |

## Next

| Work | Notes |
|---|---|
| **Fading and shadowing** | The first physics after the split. Rician fast fading per pulse and a spatially correlated, log-normal shadowing field frozen in space (spectral method), from the random streams `fast_fading` and `shadowing` (contract section 8). Fitted in uavrt_sim against the validation residuals (MAD 3.5 to 6 dB, 10 to 18% of pulses more than 10 dB off, correlation 0.3 at 5 to 40 m, 0.06 beyond 80 m); the model and its API live here. Contract section 13 written 2026-12-16 (Rician fast fading plus an exponentially correlated shadowing field, both functions of position; no draws per pulse). Built by task rp1-1 and merged 2026-12-16 (`fading.py`, `Link.faded_power`); uavrt_sim fits K, sigma and the correlation distance next (its task w4-1). |
| **Signal file schema 2** | The file format still says `tag` and `drone` (schema 1, contract section 7). Rename to transmitter and platform, bump the schema, keep reading schema 1. Also from uavrt_sim's w2-1 and w2-3 reports: define `elevation_sources` (names in priority order, comma-separated) and the volume's extra variables; give section files the transmitter's position (`tx_along_m`, `tx_height_agl_m`); define "above the transmitter" (its ground plus its height). |
| **Viewer: a generic point layer** | The viewer draws measured pulses in uavrt_sim's CSV layout. Replace with a layer of points with values that any project fills; uavrt_sim supplies its pulses through it. Then, for uavrt_sim: measured minus predicted coloring. |
| **Default volume heights** | 10 to 120 m today; flights over falling ground go to 168 m above the ground below. Proposed: 10, 20, 30, 45, 60, 90, 120, 150, 200, 250 m. |
| **Batched link, shadowing covariance, edge cases** | Requested 2026-12-16 by the localization project (a pinned user of rf_prop). Contract section 14; task rp1-2 (`/rp1-2`). The batch is first about speed with identical numbers; a faster far model that changes numbers waits for the task's timings and a decision. The localization project's answers (2026-12-16, suggested by its session, not yet confirmed by Michael): candidates on about 2 by 2 km at 10 to 20 m spacing (10,000 to 40,000), platform inside that area at 30 to 120 m above ground, so most pairs are beyond the blend and the far model is the bottleneck; an opt-in faster far model (`far_model="fast"`, exact the default) is acceptable at up to 0.5 dB RMS and 1 dB at any point, with a test of that bound. Their idea: terrain profiles once along radials from the platform, interpolated across candidates. The coordinator's caution: a radial prefix saves building profiles, not the P.1812 evaluation at each distance, which is the cost; it only pays if the evaluations are coarsened (for example every few degrees and every 100 m) and interpolated, and whether that stays within 1 dB on rough lidar terrain is for a test to say. Plan: rp1-3, after rp1-2's timings. Release (v0.2.0, new public API) after rp1-2 merges; `CHANGELOG.md` lists what changed. |
| **Link speedups** | From uavrt_sim's w2-1 report, items 2 to 6 (item 1, axes once per attitude, is done): reuse the two-ray value in the height correction; one terrain profile per column; the two-ray model over all heights at once; skip parsing P.1812's notes for maps; open elevation data only for the volume's area. Identical results required. |
| **The hanging antenna** | A NEC model of the whip with its coax and chokes, as a pattern file. The validation found the null overhead shallower than the ideal dipole's. |
