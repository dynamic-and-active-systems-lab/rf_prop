---
description: "Task rp2-1: rank the causes of the model's misfit to the field data (deep fades, weak signals predicted too weak, the shallow null overhead) with numbers, before any model change"
---

You are task rp2-1 (task id `rp2-1-residual-diagnosis`) in `~/Developer/rf_prop`. Before anything
else, make your own worktree and branch, `rp2-1-residual-diagnosis`, as `CLAUDE.md` describes under
"Your branch and folder", and work only there. Then read these, in order:

1. `CLAUDE.md`: how this repository is worked on, the rules every task follows, and the paragraph
   on the `studies/` folder.
2. `docs/INTERFACES.md`: section 2 (frames; the hanging antenna's axes), section 3 (how the
   quantities combine), section 6 rule 8 (ideal patterns have exact nulls), section 7 ("Antenna
   pattern CSV"; a scenario's `antenna.pattern` may be a path to one), section 13 (fading and
   shadowing).
3. In uavrt_sim (`~/Developer/uavrt_sim`, read-only to you): the Cumbria validation report
   (`validation/cumbria/report/report.html`), its Summary, Conclusions and the sections "Each
   flight in time order", "Angle, and the burrows", "The range line" and "The scatter about the
   model"; the reports of task w4-1, the fading fit, and task w4-2, the detection curves
   (`docs/reports/w4-1-fading-fit.md`, `docs/reports/w4-2-detection-curves.md`); and the READMEs
   of `validation/cumbria/` and `validation/cumbria/fading_fit/` for the data's columns.
4. `rf_prop/link.py` and `rf_prop/antenna.py`.
5. `~/Developer/uavrt/docs/WRITING_RULES.md`, for your report.

## What this task is

uavrt_sim compared this model with pulses a drone heard over radio tags at known positions. A
**residual** below is a heard pulse's measured power minus the model's median prediction plus one
offset per tag, where the offset is the median residual over that tag's pulses (w4-1's
definition, `compare.fit_offset_db` in uavrt_sim's `validation/cumbria/comparison/compare.py`). A
**deep fade** is a residual more than 10 dB below the median. Three findings are open:

1. **Too few deep fades.** With w4-1's fitted fading (Rician K-factor 0 dB, shadowing standard
   deviation 3.6 dB, correlation distance 80 m), the model gives about half the measured share of
   deep fades on the range line and at the Ponui kiwi CH19, and no setting of the three values
   matches the low tail and the correlation over 5 to 20 m together (w4-1, items 6 and 7).
2. **Weak signals predicted too weak.** Among heard pulses, the measured level rises only 0.52 to
   0.95 dB per dB of predicted level, and 113 pulses were missed where the model plus fading
   expects 323 (w4-2, item 6).
3. **The null overhead is shallower than the ideal dipole's.** Over tag B the model predicts a
   deep dip with the drone straight overhead that the data do not show (validation report).

The candidate causes, from the plan's "Deep fades" and "The hanging antenna" rows:

- **(a) a filled null:** the real whip on its coax and chokes does not have the ideal dipole's
  exact null straight down;
- **(b) swing:** the whip hangs on about 4.6 m of cable and swings, tilting its pattern;
- **(c) height near the ground:** the median model's error changes with the drone's height over
  one spot (w4-1, item 3, found pairs of pulses at the same spot but different heights differ far
  more than pairs at the same height);
- **(d) a direction term per tag:** the tag's surroundings make it stronger in some directions
  (tag B was heard about 10 dB more strongly from the north than from the south);
- **(e) a fast-fading law with a heavier low tail** than the Rician for the same variance, such as
  Nakagami-m with m below 1;
- **(f) the regression effect:** prediction error that is independent of the truth flattens the
  slope of measured on predicted, and keeping only heard pulses flattens it further at low levels.

They overlap. The pulses predicted far weaker than the rest are mostly those near the ideal null,
so (a) may explain part of findings 1, 2 and 3 at once. This task measures how much of each
finding each cause accounts for. It changes no model code and no contract. Its ranking decides
which model change comes first.

**You own** (besides your report, `docs/reports/rp2-1-residual-diagnosis.md`, and any figures in
`docs/reports/rp2-1-residual-diagnosis/`): the folder `studies/rp2-1-residual-diagnosis/`, with its
scripts, a `requirements.txt`, a `README.md` that defines every output file, and the small tables
and figures it writes. Everything else in rf_prop is read-only, and all of uavrt_sim.

**Data.** Read uavrt_sim's files where they are and copy none of them into rf_prop; derived
tables are fine. Record in the report the uavrt_sim commit you read
(`git -C ~/Developer/uavrt_sim rev-parse HEAD`).

- Primary: the three Cumbria surveys and the range line. w4-1's
  `validation/cumbria/fading_fit/predictions.csv.gz` holds every heard and missed pulse with the
  drone's position and attitude, the measured level, the noise and the current model's
  prediction.
- Held out, to see whether conclusions carry over: the dropped collar and the two Ponui kiwis
  (same file; the datasets are `validation/cumbria-dropped-tag/` and `validation/ponui/`). At Ponui
  the whip was untrimmed and the receiver outside its shield, so report Ponui separately.
- The long-range flight only where you say why: the tags' power in their mortality mode is not
  known.
- Lidar is in `~/uavrt_sim_data` (`scenario.data_dir()`).
- The drone's attitude and acceleration at full rate are in the raw PX4 flight logs (`.ulg`), in
  Michael's OneDrive; `validation/cumbria/scripts/config.py` in uavrt_sim gives their paths and the
  environment variable `UAVRT_FLIGHT_DATA`. The range line has no PX4 log.

**Packages.** The study's own environment may add `pyulog` (reading PX4 logs) and `matplotlib`;
list them in the study's `requirements.txt`. Do not change `pyproject.toml`.

## Do

0. **Reproduce.** Run the link model at every heard and missed pulse of the primary and held-out
   sets with rf_prop as on your branch, with the scenarios uavrt_sim used (its
   `fading_data.py` and `validation/cumbria/report/scenarios/` show how; import its modules
   read-only, as it does). Compare with w4-1's predictions and give the largest difference.
   Every later step uses the same pulses, w4-1's selection (drone at least 6 m above take-off),
   w4-1's **predicted SNR** (predicted power plus the tag's offset minus the median noise density
   of that tag's heard pulses in the flight), and per-tag offsets refitted for each model variant.
1. **Where the misfit is.** Per tag and pooled, tabulate for heard pulses the median residual, the
   MAD (median absolute deviation), the deep-fade share and the slope of measured on predicted, and
   for all pulses the share heard, against: the elevation angle from the drone down to the tag (at
   least 0-30, 30-60, 60-75, 75-85 and 85-90 degrees), ground distance, height above the tag's
   ground, azimuth from the tag (8 sectors) and predicted SNR. Say where the deep fades and the
   shallow slope concentrate.
2. **The null (a).** Write pattern CSV files (contract section 7) of the half-wave dipole with its
   null filled: power gain equal to the dipole's plus a constant F dB below the dipole's peak, for
   F = 10, 15, 20, 25, 30 and 40 dB, and the ideal dipole as F = infinity. Rerun the link with each
   (`antenna.pattern` takes the file's path). For each F, refit the offsets and report: the median
   residual by elevation bin; the pooled MAD and 10-90% range; the deep-fade share; the slope of
   measured on predicted; and the number of heard pulses at predicted SNR below 0 dB and below 6 dB.
   If w4-2's field comparison (`field` in uavrt_sim's `validation/detection/bench_field.py`) can be
   called read-only with your predictions, also give its expected number of missed pulses for the
   ideal dipole and the best F; if it cannot without changing it, say so and skip it. Give the F the
   data favor and how tightly they pin it (a profile of one robust loss against F), and check it on
   the held-out sets. The constant floor is a stand-in for measuring how much fill the data want,
   not a model of the antenna.
3. **Swing (b).** First a bound: for each pulse, the largest change in receiving gain if the whip
   tilts by up to 5, 10 and 20 degrees in any direction, for the ideal dipole and for the best F
   from step 2; report what share of deep fades lie where a 10-degree tilt can change the gain by
   10 dB or more. Then, for the surveys, the drone's tilt and horizontal acceleration at each pulse
   and over the 5 s before it, from the PX4 logs, and whether deep fades and the differences
   between hovering pulse pairs (w4-1, item 4a) relate to them. A pendulum driven by the drone's
   acceleration (cable plus whip, about 5 m, a period near 4.5 s) is allowed as a diagnostic; state
   its assumptions, and fit nothing to it.
4. **Height near the ground (c).** From the take-off climbs and any vertical legs, the residual
   against height above the tag's ground over one spot, and whether the change is a smooth trend
   (the median model's error with height) or added scatter. The deep-fade share by height above the
   tag's ground.
5. **Direction term (d).** Per tag, fit the residual against azimuth from the tag with first and
   second harmonics, separately above and below 60 degrees elevation. Report the variance removed
   and the deep-fade share before and after, and whether the fit carries over between flights of
   the same tag (fit on two surveys, test on the third).
6. **What remains (e, f).** Apply the corrections steps 2 to 5 support (say which), then:
   - the deep-fade share, and whether deep fades come singly (both neighboring pulses, 1.5 s away,
     are not deep: the scale of fast fading) or in runs (the scale of shadowing);
   - the slope of measured on predicted; and, by simulation with rf_prop's `FadingField`, w4-1's
     fitted values and w4-1's detection curve, the slope that fading plus keeping only heard pulses
     gives with an exact model. The gap between that slope and the measured one is the part of
     finding 2 that is model error;
   - whether a fast-fading part with a heavier low tail, holding the variance the measured
     semivariogram at 5 to 20 m allows (w4-1, item 7), reproduces the remaining tail: compare
     Nakagami-m for m from 0.5 to 1 with the Rician, using the distribution of 10 log10 of a gamma
     variable combined with the shadowing and 1.7 dB of noise per pulse. Quantiles only; no field
     simulation is needed.
7. **Ranking.** One table: for each cause (a) to (f), how much of each finding it accounts for
   (the deep-fade share above the fading model's, the slope's shortfall from 1, the heard pulses at
   low predicted SNR, the residual at steep elevation), with uncertainty from a block bootstrap as
   in w4-1 for the main numbers, and what evidence each rests on.

## Done when

`python studies/rp2-1-residual-diagnosis/run.py --check` re-creates every output table in a
temporary folder and matches byte for byte; the report gives every step's answer and says plainly
what was not checked; `python -m pytest -m "not network"` still passes. The whole study should run
in under about 30 minutes on Michael's Mac: use `workers` in the batched link call, and cache link
results in `studies/rp2-1-residual-diagnosis/cache/` (ignored by git).

## Report

Write `docs/reports/rp2-1-residual-diagnosis.md` in the format `CLAUDE.md` gives, leading with the
ranking, then commit, push and open a draft pull request as `CLAUDE.md` says. Under "For the
coordinator": the ranking, the first model change you would make and the contract sections it
touches, and what uavrt_sim would have to rerun or refit after it. Under "For Michael": anything only
he can supply, such as a measurement that would settle a question the data leave open.

## Out of scope

Any change to the `rf_prop` package, its tests or the contract; any change to uavrt_sim; NEC
modeling of the antenna; fading values for use in simulation (uavrt_sim fits those); the detection
model. Build no model change, however clear the ranking.

## Addendum, 2026-12-18 (sent to the running task by Michael)

uavrt_sim's fast replay of the five Cumbria flights (its task w5-1, `docs/reports/w5-1-fast-replay.md`,
read-only) shows the prediction falling too fast with distance beyond about 500 m, where this
model's blend has gone fully to ITU-R P.1812 (blend 250 to 500 m by default): range-line tag A
heard 28 times from 500 to 1,000 m in simulation against 104 in the field, all on the 400 ft leg to
the southwest; close in, range-line tag A's 95% SNR point is 8.5 dB too high. A constant offset does
not fix both. Add one cause to the list:

- **(g) a distance trend in the median model:** the near model (two-ray), the far model (P.1812) or
  the blend falling off faster with distance than the field, for example from the missing surface
  wave for a transmitter close to the ground (contract section 9, gap 1).

In step 1, give the residual against ground distance per flight and per leg, so a trend with
distance (g) can be told from one with direction (d), and give its slope against log10 of
distance. Using the report's `predictions.csv.gz` (it holds the near and far model's losses
separately), say whether the trend comes from the near model, the far model or the blend. Use the
range line as the main evidence for distance; the long-range flight only with the caveat that the
tags' power in mortality mode is unknown. Include (g) in the ranking. Still build no change.
