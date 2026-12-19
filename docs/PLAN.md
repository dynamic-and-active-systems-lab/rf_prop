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
coordinator's cloud session cannot push tags), and the coordinator moves uavrt_sim's pin on its
`main` after rerunning its validation; Michael pushes.

## Released

| Version | Commit | What |
|---|---|---|
| v0.1.0 | 86a22de | The split: generic names (transmitter, receiver, platform), `scenario_from_dict`, the command hooks, the contract (rf_prop #1). The tag is on #1's merge, so the package reports `0.1.0.dev0`; `main` says `0.1.0` since #2. v0.2.0 brings the two back in line. |
| v0.2.0 | the merge of rp1-2 plus the version bump (see `CHANGELOG.md`) | Fading and shadowing (contract section 13, task rp1-1); the batched link call, shadowing covariance, null floor, `OutsideTerrainError`, `k_factor_db: .inf` and `__version__` (section 14, task rp1-2). Results changed for the same inputs: none. |
| v0.3.0 | the commit adding `workers` (see `CHANGELOG.md`) | `workers` for the batch: the transmitter positions split over worker processes (section 14). Results changed for the same inputs: none. |
| v0.4.0 | 45be787 | Constant-altitude volumes and sections, and background maps (hillshade, LINZ aerial imagery) in the viewer (section 7, task rp1-3). Results changed for the same inputs: none. |

## Next

| Work | Notes |
|---|---|
| **Diagnosis of the field misfit (task rp2-1)** | Done and merged 2026-12-18 (`docs/reports/rp2-1-residual-diagnosis.md`). Ranking: (g) the far model predicting 8 dB more loss than two-ray beyond 500 m for tag A (not tag B) first; (d) a direction term per transmitter (tag B's, repeatable: belongs to uavrt_sim's tag model) second; (c) the median model's error with height near the ground third; (a) a filled null only at steep elevation (pooled data and the collar favor a floor about 10 dB below peak); swing, a heavier-tailed fading and the regression effect negligible. The coordinator's review adds a hypothesis for (g): terrain within a few meters of a transmitter near the ground (tag A sits in a hollow) becomes a diffracting edge for P.1812 once rule 1 raises the transmitter to 1 m. |
| **Next model change: how the far model meets the near model** | Proposed 2026-12-18. Deferred 2026-12-19: Michael listed beyond 500 m as a known limitation (contract section 9, gap 8), since path planning far out needs the gradient's direction more than its level. To pick up when Don Gagne's answers on his test collar or a designed field test (a line flown both ways from a tag in the open) arrive; test switching on elevation angle or terrain clearance, not only distance. A study task first, no package change: test, at every pulse, (1) the terrain near the transmitter handled by the near model only (P.1812's profile starting some distance out, or smoothed there), (2) a later blend, (3) a blend that matches the two models' levels, each against the range line, the surveys, the collar and the long-range flight (with its caveat), and list which predictions move by how much at 0.5 to 2.2 km. Then one change to the package and the contract (sections 3, 6 rules 1 and 4, 7's `propagation` keys), released with its changed results. |
| **Signal file schema 2** | The file format still says `tag` and `drone` (schema 1, contract section 7). Rename to transmitter and platform, bump the schema, keep reading schema 1. Also from uavrt_sim's w2-1 and w2-3 reports: define `elevation_sources` (names in priority order, comma-separated) and the volume's extra variables; give section files the transmitter's position (`tx_along_m`, `tx_height_agl_m`); define "above the transmitter" (its ground plus its height). |
| **Viewer: background maps and altitude levels** | Asked for by Michael on 2026-12-17 for planning the Ponui trip: a hillshade and aerial imagery (LINZ Basemaps, CC BY 4.0) under the signal in the map and 3D views, and volumes at constant altitude above sea level, set from the highest ground on the map. Contract section 7 updated; built by task rp1-3 and merged 2026-12-18 (release 0.4.0). Open: read LINZ's attribution page in a browser (the task's reading was refused); the first real tile download. |
| **Viewer: a generic point layer** | The viewer draws measured pulses in uavrt_sim's CSV layout. Replace with a layer of points with values that any project fills; uavrt_sim supplies its pulses through it. Then, for uavrt_sim: measured minus predicted coloring. |
| **Default volume heights** | 10 to 120 m today; flights over falling ground go to 168 m above the ground below. Proposed: 10, 20, 30, 45, 60, 90, 120, 150, 200, 250 m. |
| **Faster batch for the localization project** | rp1-2 measured, for 100 by 100 candidates against one platform position: 0.57 to 0.72 s when 23% of pairs are beyond the blend, about 3.4 s when 95% are (the localization project's 2 by 2 km grid). Py1812's loss calculation is 74 to 83% of the time. Michael chose worker processes (2026-12-16): `workers` added by the coordinator, release 0.3.0, same numbers. Still open, only if the localization project needs more speed than its cores give: an opt-in approximate far model (`far_model="fast"`), which it would accept at 0.5 dB RMS and 1 dB at any point, with a test of the bound. Their idea of profiles along radials saves building profiles but not the P.1812 evaluations, which are the cost, so it only pays if the evaluations are coarsened and interpolated. |
| **Link speedups** | From uavrt_sim's w2-1 report, items 2 to 6 (item 1, axes once per attitude, is done): reuse the two-ray value in the height correction; one terrain profile per column; the two-ray model over all heights at once; skip parsing P.1812's notes for maps; open elevation data only for the volume's area. Identical results required. |
| **Deep fades** | From uavrt_sim's fading fit (task w4-1, 2026-12-17: K 0 dB, sigma 3.6 dB, 80 m). Section 13's model gives about half the measured share of pulses more than 10 dB down on the range line and at Ponui tag CH19, and no setting matches the low tail and the 5 to 20 m correlation together. Candidates, none chosen: a fast-fading law with a heavier low tail for its variance (Nakagami-m with m below 1, or a K that varies with place); deep fades from the hanging antenna swinging into its null (depends on attitude, not position; see the next row); shadowing that changes with height near the ground; a per-transmitter, direction-dependent term (tag B's 10 dB, which now sits in the fitted sigma). uavrt_sim's detection curves are done (its task w4-2); task rp2-1 ranks these candidates first. |
| **The hanging antenna** | A NEC model of the whip with its coax and chokes, as a pattern file, and its swing from flight logs. The validation found the null overhead shallower than the ideal dipole's; task rp2-1 measures how much fill the data want and whether swing can matter. |
