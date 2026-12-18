# Study rp2-1: what causes the median link model's misfit to the field data

Task rp2-1 (`docs/tasks/rp2-1-residual-diagnosis.md`). It measures how much of three open findings
about rf_prop's median link model each candidate cause accounts for, before any model change. The
findings are uavrt_sim's (tasks w4-1 and w4-2): too few deep fades in the fading model, weak signals
predicted too weak (a slope of measured on predicted level below 1), and a null overhead that is
shallower than the ideal dipole's. The causes: (a) a filled null, (b) swing of the hanging antenna,
(c) the model's error with height near the ground, (d) a direction term per tag, (e) a fast-fading
law with a heavier low tail, (f) the regression effect and selection of heard pulses, and (g) a
distance trend in the median model (added by the coordinator on 2026-12-18). The findings are in
`docs/reports/rp2-1-residual-diagnosis.md`. Nothing here changes rf_prop or uavrt_sim.

This is a study of the model against another project's field data, outside the package (CLAUDE.md,
rule 6): it reads uavrt_sim's files where they are and copies none of them. Nothing in `rf_prop/` or
`tests/` imports from it.

## Running it

From the rf_prop repository root, with rf_prop installed (`pip install -e .`) and
`pip install -r studies/rp2-1-residual-diagnosis/requirements.txt`:

```bash
python studies/rp2-1-residual-diagnosis/run.py            # tables/, patterns/, and the figures in
                                                          # docs/reports/rp2-1-residual-diagnosis/
python studies/rp2-1-residual-diagnosis/run.py --check    # re-create every table and pattern file in a
                                                          # temporary folder, compare byte for byte
```

It needs:

- uavrt_sim at `~/Developer/uavrt_sim` (or `$UAVRT_SIM`): w4-1's
  `validation/cumbria/fading_fit/predictions.csv.gz` (every heard and missed pulse), its scenarios,
  the datasets' `tracks.csv`, and w4-2's tables in `validation/detection/uavrt_detection/`. Its modules
  (`fading_data`, `fading_stats`, `fit_fading`, `bench_field`, `grouping`) are imported read-only.
- the Graythwaite and Ponui lidar in the shared data folder (`rf_prop.scenario.data_dir()`);
- the three surveys' PX4 logs, in Michael's OneDrive `FLIGHT_TESTING_DATA/2026-11-29-PX4_LOG_ARCHIVE/`
  or `$UAVRT_FLIGHT_DATA` (as uavrt_sim's `validation/cumbria/scripts/config.py`).

The link model is run with rf_prop's batched call at every pulse 31 times: rf_prop's closed-form dipole, the
29 finite fill levels, and the fill-free pattern file (checked against the closed form). The results
and the PX4 extracts are cached in `cache/` (ignored by git; delete it to recompute everything). A
full run took about 2 minutes on Michael's Mac with the cache filled and 5.0 minutes from an empty
cache (measured 2026-12-18).

## Words

- **Group**: one dataset, kind of flight and tag, as w4-1 fits offsets: the three surveys pooled per
  tag (survey A, survey B), the range line per tag, the long-range flight per tag, the collar, and
  the two Ponui kiwi (CH19, Mauri). **Primary set**: survey A and B and range line A and B.
- **Residual**: measured density (SNR plus noise density) minus (predicted power plus the group's
  offset), dB. The offset is the median of measured minus predicted over the group's heard pulses
  with the drone at least 6 m above take-off, refitted for every model variant.
- **Predicted SNR**: predicted power plus the offset minus the median noise density of the tag's
  heard pulses in that flight (w4-1).
- **Deep fade**: a heard pulse with a residual below -10 dB.
- **Slope**: least squares of measured level on predicted SNR within each group (each group's means
  removed), over heard pulses at predicted SNR of at least 8 dB (w4-2's calibration line).
- **Elevation**: of the drone's antenna seen from the tag, degrees above the horizontal (90 is
  straight overhead). **Azimuth from the tag**: of the drone, clockwise from north.
- **Height above the tag's ground**: the drone's height above sea level minus the elevation data's
  ground at the tag (the antenna hangs 5 m lower).
- **Leg**, **vertical segment**: `legs.py`.
- **Block bootstrap**: w4-1's blocks, consecutive pulses of one tag and flight spanning at least
  240 m of flown path, resampled within each tag and flight, 200 resamples.

## Scripts

| File | What it does |
|---|---|
| `run.py` | The study: builds the shared context, runs steps 1 to 7, writes tables and figures; `--check`. |
| `common.py` | Pulses, the link at every pulse (cached), offsets, residuals, statistics, bootstrap blocks, table writing. |
| `legs.py` | Legs and vertical segments from the tracks. |
| `patterns.py` | The null-filled dipole pattern files. |
| `detection.py` | w4-2's field comparison, called read-only. |
| `px4.py` | Attitude and velocity from the PX4 logs. |
| `step1.py` to `step7.py` | One per step of the brief; each docstring defines its tables. |
| `rp2_figures.py` | The report's figures. |

## Output files

All in `tables/` unless said otherwise. Numbers are written with four decimals (`reproduce.csv`
fifteen, `null_csv_check.csv` six). Empty cells mean not defined (too few pulses, or not applicable).

| File | What it holds |
|---|---|
| `reproduce.csv` | Step 0: the largest difference between this run's prediction and w4-1's, per dataset; the number of infinite predictions. |
| `where.csv` | Step 1: per group and pooled set, against elevation, ground distance, height above the tag's ground, azimuth from the tag (8 sectors) and predicted SNR: heard and expected pulses, share heard, median residual, MAD, deep fades and their share, the bin's share of the set's deep fades and of its heard pulses, slope. |
| `distance_legs.csv` | Step 1 (g): the median residual in distance bins per group, flight and leg, for the default blend, the two-ray model alone and P.1812 alone (each with its own offsets); the median far-minus-near loss and blend weight in the bin; the leg's course, mean azimuth from the tag and whether it approaches or leaves the tag. |
| `distance_slopes.csv` | Step 1 (g): the residual's slope against log10 of ground distance, dB per decade, per group, flight and leg, for the three models, over all pulses and beyond 250 m. |
| `null_fill.csv` | Step 2: per fill level F (`in_brief_table` marks the brief's values) and set: MAD, 10-90% range, deep-fade share, slope, heard pulses at predicted SNR below 0 and 6 dB, median residual and pulse count per elevation bin. |
| `null_profile.csv` | Step 2: the robust loss (sum of Huber's rho of residual over a fixed scale) against F per set, and minus its minimum. |
| `null_bootstrap.csv` | Step 2: the best F per set, and its percentiles over 200 block resamples. |
| `null_field.csv` | Step 2: w4-2's field comparison with w4-1's predictions (a check: w4-2 found 323.3 expected misses), the ideal dipole, the best F, and the two-ray model alone (cause g) with either pattern: pulses, heard, missed, expected misses (per-pulse curve, group model, calibrated lines), the fitted offset, and per group. |
| `null_csv_check.csv` | Step 2: the F = infinity pattern file through the link against rf_prop's closed-form dipole. |
| `swing_bound.csv` | Step 3: per pattern, tilt bound and set: median and 90th percentile of the largest gain change; shares of heard pulses and of deep fades where the gain can drop by 3 and 10 dB or more. |
| `swing_alignment.csv` | Step 3: PX4 positions at the pulses' UTC times against the pulses' own positions (the time alignment check). |
| `swing_flight.csv` | Step 3: surveys; residual and deep-fade share against the drone's tilt, horizontal acceleration (at the pulse and largest over 5 s before), the pendulum's tilt and its gain change; the slope and rank correlation of residual on the pendulum's gain change; deep fades against the rest (medians, Mann-Whitney p). |
| `swing_hover.csv` | Step 3: w4-1's hover pairs (count and per-pulse scatter, a check against w4-1's 133 pairs and 1.70 dB) and, on the surveys, the rank correlation of the pair difference with changes in tilt, acceleration and the pendulum's gain. |
| `height_vertical.csv` | Step 4: per vertical segment and tag: pulses, heights, median residual, the quadratic and running-median trends' ranges, linear slope per 10 m, residual at the lowest and highest fifth of heights, scatter raw and about the trend, deep-fade share. |
| `height_profile.csv` | Step 4: median residual against height above the tag's ground over the vertical segments. |
| `height_semivariogram.csv` | Step 4: semivariogram of pairs under 5 m apart horizontally, by height difference: all pairs, pairs in one vertical segment raw, and with the segment's trend removed. |
| `height_deep.csv` | Step 4: deep-fade share by height above the tag's ground, all heard pulses. |
| `direction_fit.csv` | Step 5: per group and elevation band: variance removed, MAD and deep-fade share before and after, the harmonics' amplitudes, the strongest direction, octants covered. |
| `direction_carryover.csv` | Step 5: fit on two surveys and test on the third, and surveys to range line: the same measures on the test pulses, and how much of the test lies near training azimuths. |
| `remain_corrections.csv` | Step 6: the model sets (letters of the corrections applied) and the direction cells fitted. |
| `remain_deep.csv` | Step 6: per set and model: deep fades, single, in runs, next to a miss; the single share if independent; the fading model's simulated deep-fade share (mean and sd over 100 seeds) and single share; the excess. |
| `remain_slope.csv` | Step 6: per set and model: measured slope; simulated slope of an exact model with w4-1's and w4-2's detection curves (mean, seed sd, share heard); the gap (model error); heard pulses at low predicted SNR. |
| `remain_tail.csv` | Step 6: measured quantiles, deep-fade share and semivariogram (5-20 m, 80-160 m) and the fast variance they allow; per fast-fading law and parameter and two shadowing choices: fast variance, implied 5-20 m semivariogram, quantiles, deep-fade share. |
| `ranking.csv` | Step 7: per cause and finding: the baseline value, how much the cause accounts for alone and last, with block-bootstrap 2.5-97.5% bounds, its share of the finding, notes and the evidence. |
| `ranking_models.csv` | Step 7: each model set's four findings with bootstrap bounds. |
| `patterns/dipole_fill_F*.csv` | Step 2: the pattern files for the brief's F values, 10, 15, 20, 25, 30 and 40 dB and infinity (contract section 7). The profile's other values are written to `cache/patterns/` on every run. |

Figures, in `docs/reports/rp2-1-residual-diagnosis/` (re-drawn by every run, not compared by
`--check`, since PNG bytes depend on the matplotlib version and fonts): `where.png`, `distance.png`,
`null.png`, `height.png`, `ranking.png`.

## Checked

`--check` re-creates every table and pattern file in a temporary folder and compares bytes. Every
run also reproduces w4-1's predictions (`reproduce.csv`), w4-1's hover pairs (`swing_hover.csv`) and
w4-2's field comparison (`null_field.csv`, first row). Versions used: Python 3.12, numpy 2.5.5,
pandas 3.1.2, scipy 1.18.1, pyulog 1.4.0, matplotlib 3.11.2, rf_prop at this branch (0.4.0).
