# Report: task rp2-1, the causes of the model's misfit to the field data, ranked

**Status:** done. **Date:** 2026-12-18. **Branch:** `rp2-1-residual-diagnosis`, commit 36cfda9 (this line added after). **Pull request:** draft. **uavrt_sim read
at:** `0d66d4ada82edb72b670bee4415e168344d808d1`. No model code, test or contract was changed.

The distance trend in the median model (cause g, from the coordinator's addendum) ranks first. On the range
line beyond 500 m the default model predicts tag A 9 to 10 dB weaker than measured where the two-ray
model alone is within -1 to +4 dB. It accounts for most of the heard pulses predicted below 6 dB SNR
(69 of 80) and a quarter to a third of the slope's shortfall. A direction term per tag (d) and the
model's error with height over one spot (c) come next. Between them they account for the rest of the
excess deep fades, and with (g) they bring the deep-fade share to what w4-1's fading model gives. The
filled null (a) explains a third of the excess at steep elevation and nothing else. Swing (b), a
heavier-tailed fast fading (e) and the regression effect (f) account for almost none of any finding.
So the first model change I would make is to how the near and far models are joined. The numbers
are below. Each comes from `studies/rp2-1-residual-diagnosis/run.py`, whose tables re-create byte for
byte.

## The ranking

Words used throughout. The **primary set** is the heard pulses of the three Graythwaite surveys and the
range line, with the drone at least 6 m above take-off (4,137 pulses; w4-1's selection). A
**residual** is the measured signal density minus the predicted power plus one **offset** per tag and
flight kind: the median of measured minus predicted over that group's heard pulses, refitted for
every model variant (w4-1's definition). The **predicted SNR** is the predicted power plus the offset
minus the median noise of the tag's heard pulses in that flight (also w4-1's). A **deep fade** is a
residual below -10 dB. The **slope** is w4-2's: least squares of measured level on predicted SNR within
each group, over heard pulses at predicted SNR of 8 dB or more. **Elevation** is the drone's angle above
the horizontal as seen from the tag, so 90 degrees is straight overhead.

The four findings as numbers, on the primary set, with the ideal dipole and the default blend:

- **F1**: the deep-fade share minus the share that w4-1's fading model (Rician K 0 dB, shadowing
  3.6 dB with an 80 m correlation distance, 1.7 dB of noise, 100 seeds) gives at the same pulses.
  It is 9.6% against 7.6% (seed-to-seed sd 0.6), so 2.0 percentage points.
- **F2a**: the slope's shortfall from 1, here 0.247 (slope 0.753).
- **F2b**: the share of heard pulses at predicted SNR below 6 dB, here 1.93% (80 pulses).
- **F3**: the median residual at 60 to 90 degrees elevation, here +6.7 dB (73 pulses).

For each cause, the table gives how much it accounts for **alone**: the finding with the baseline
model minus the finding with only that cause's correction. Brackets give the 95% range over 200
block-bootstrap resamples (w4-1's blocks of 240 m of flown track, offsets refitted each time). The
corrections are defined in the steps below. Where the causes overlap, `ranking.csv` also gives each one
**last**, the change from adding it to the other three.

| Cause | F1, excess deep fades (points) | F2a, slope shortfall | F2b, heard below 6 dB (points) | F3, steep residual (dB) | Rests on |
|---|---|---|---|---|---|
| (g) distance trend | +0.63 [-0.17, +1.21] | +0.060 [+0.012, +0.103]; last +0.093 | +1.67 [+0.09, +3.29] | -1.3 | step 1: two-ray against P.1812 along each leg |
| (d) direction per tag | +1.09 [-0.25, +2.43]; last +1.26 [+0.19, +2.42] | +0.046 [0.000, +0.100] | +1.14 [0, +3.39]; last 0 | -1.8, unstable | step 5: in-sample fits; out of sample only for tag B above 60 degrees |
| (c) height over one spot | +0.56 [+0.07, +0.96] | +0.035 [+0.017, +0.062] | +0.15 [0, +0.48] | +0.1 | step 4: the climbs' semivariogram by height difference |
| (a) filled null, F = 10 dB | -0.10 [-0.27, +0.25] | -0.004 [-0.013, +0.004] | -0.02 | +2.27 [+1.66, +4.18] | step 2: link rerun with 30 fill levels |
| (b) swing | +0.02 [-0.24, +0.30] | -0.003 [-0.006, 0.000] | 0 | -0.4 | step 3: tilt bound, pendulum from the PX4 logs |
| (e) heavier fast-fading tail | -0.12 (Nakagami against Rician at equal allowed variance) | | | | step 6: quantiles by Monte Carlo |
| (f) regression effect and selection | | +0.004 to +0.035 | | | step 6: simulated exact model |

With (a), (g), (c) and (d) together, F1 is -0.03 points [-1.06, +0.59], F2a 0.088 [0.032, 0.167],
F2b 0.17% and F3 +6.0 dB. `docs/reports/rp2-1-residual-diagnosis/ranking.png` shows the "alone" column.

How to read three of these. The (d) correction is fitted in-sample, five terms per tag and elevation band, so
its F1 and F2b numbers are upper bounds. All of its F2b share is on range line A (69 pulses below 6 dB
become 22), where azimuth and distance move together along the legs, and it falls to 0 once (g) is in. (e) and (f) correct nothing: their
numbers come from simulation (step 6). F3 is made mostly of tag B, whose steep excess also has a
direction part that repeats from flight to flight (step 5).

## The steps

### 0. Reproduction

rf_prop's batched link at all 9,054 heard and missed pulses of the primary and held-out sets
(Graythwaite, the dropped collar, the two Ponui kiwi), with w4-1's scenarios, matches w4-1's
`predictions.csv.gz` to at most 3.4e-12 dB, with no infinite predictions (`reproduce.csv`). Every
later step uses those pulses. Each run also reproduces w4-1's 133 hover pairs and their 1.70 dB per
pulse (`swing_hover.csv`), w4-2's slopes (survey A 0.730, survey B 0.946, range line A 0.518, B 0.614)
and w4-2's 323.3 expected missed pulses (`null_field.csv`).

The link is run with the blend set from 0 to 1 m, so that P.1812 is evaluated at every pulse where it
can be and two-ray everywhere. The default blend (250 to 500 m) is then recomposed exactly as
`link.py` does it, which is how the two models are also compared alone. The recomposition matches
w4-1 to the same 3.4e-12 dB. The batch's `workers` option was not used: each tag is one transmitter
position against all its pulses, and `workers` splits transmitter positions only. The whole study takes
5.0 minutes from an empty cache and about 2 minutes with it, on Michael's Mac.

### 1. Where the misfit is, and the distance trend (g)

Full tables: `where.csv`, `distance_legs.csv` and `distance_slopes.csv`. Figures: `where.png` and
`distance.png`.

- **Deep fades sit among the pulses predicted strongest, at 100 to 300 m.** That band holds 46% of the
  heard pulses and 64% of the deep fades (deep-fade share 13 to 14%, against 4% at 400 to 500 m). At
  predicted SNR above 40 dB the share is 15%, and below 18 dB it is 0 to 4%. They are not near the
  null: 83% of deep fades are at 0 to 30 degrees elevation, where 86% of the pulses are.
- **The shallow slope is in the low elevations and the long distances.** At 0 to 30 degrees the slope
  is 0.65, against 1.29 at 30 to 60 degrees. The pulses predicted below 6 dB are a median +10 dB above
  their prediction, and 69 of the 80 are range-line pulses at 750 to 1,000 m.
- **The residual against distance (g).** On range line A it rises 15.6 dB per decade of distance with
  the default blend, against 6.0 with two-ray alone. It rises on both of the long legs at 122 m: the
  leg southwest, leaving the tag (+24.6 against +15.0), and the leg northeast, approaching it from the
  southwest (+24.3 against +8.9). From 500 to 1,000 m the blend's median residual is +9.3 and +9.7 dB,
  two-ray's -1.1 and +3.9 dB, and P.1812 predicts 7.8 to 8.1 dB more loss than two-ray at those
  pulses. So for tag A the trend comes from the far model, and from the step between the two models'
  levels as the blend hands over: the offset is set mostly close in, by two-ray.
- **Tag B does not show it the same way.** On range line B the bump at 400 to 500 m (+6 to +7 dB) is
  there in every model. Beyond 1 km P.1812 predicts 5.7 dB less loss than two-ray, and the data follow
  P.1812 there (blend -0.2 dB, two-ray +5.2 dB).
- **With the surveys' offsets** (same tags, same day) the range-line pulses beyond 500 m are +8.1 dB
  (tag A) and +7.1 dB (tag B) above the blend, and +1.0 and +9.9 dB above two-ray alone. Caveat: the
  range line's noise floor was 2 to 4 dB lower than the surveys' for reasons not known (uavrt_sim's
  Cumbria README). If that was a gain change rather than quieter surroundings, these levels are off by
  that much.
- **The long-range flight** (1.7 to 2.2 km), with the same caveat plus the unknown mortality-mode power,
  is +7.4 dB above the blend and +16.6 dB above two-ray with the survey offset for tag B. Within the
  flight, its own residual against log distance is not informative: it spans 0.12 decades.
- **The surveys** show the trend for tag A beyond 250 m (+21.6 dB per decade with the blend, +14.6 with
  two-ray), seen only from the north and northeast. Survey B shows -3.9 and -6.5.

What this shows: beyond about 400 m the default model predicts too little signal for both tags. For
tag A on clear paths the cause is P.1812's level against two-ray's; for tag B beyond 1 km two-ray is the
worse of the two. What it cannot show: tag A's pulses beyond 500 m all lie southwest of the tag
(azimuth 210 to 232 degrees), so
distance cannot be fully separated from direction there. That the trend appears on legs flown in
opposite directions within that sector, and is absent from two-ray, is the evidence it is the model's.

### 2. The null (a)

Pattern files of the half-wave dipole plus a constant floor F dB below its peak (`patterns/`, contract
section 7, theta every 0.25 degrees) were run through the link for 30 values of F: every 2 dB from 0 to 50 dB, 60 dB, the
brief's 15 and 25 dB, and infinity. The infinity file reproduces rf_prop's closed-form dipole to 0.0098 dB in gain at
every pulse; the link power differs by up to 0.11 dB only where the two rays cancel to 97 dB below free
space (`null_csv_check.csv`). The table for the brief's F values is `null_fill.csv`; `null.png` shows the profile.

- **The fill changes the steep pulses and nothing else.** Between F = 10 dB and no fill, the primary
  set's MAD (4.18 against 4.16 dB), deep-fade share (9.6% either way), slope (0.748 against 0.752) and
  heard pulses below 0 dB and 6 dB predicted SNR (5 and 81 against 5 and 80) barely move. The median
  residual at 60 to 75 and 75 to 85 degrees goes from +6.2 and +18.2 dB to +3.7 and +11.2 dB.
- **The tags disagree.** Profile of the robust loss (Huber's, residual over a fixed scale) against F:
  pooled best F = 10 dB, 95% bootstrap range 4 to 60. Tag B wants almost an isotropic antenna (best 2
  dB, range 0 to 10). Tag A wants little fill (22 dB, 12 to infinity). With no fill, tag A's steep pulses already sit at -0.1 and +0.7
  dB. At F = 10, A's go to -3.3 and -4.3 while B's stay at +6.6 and +11.7.
- **Held out.** The collar wants 8 dB (0 to 60); its steep median of +5.7 dB at 60 to 75 degrees goes to
  +4.8 at F = 10. Ponui wants 60 dB (24 to infinity), but its antenna was untrimmed and is not the
  same setup.
- **Detection.** w4-2's field comparison (`bench_field.field` in uavrt_sim, called read-only with this
  study's predictions) expects 323.3 missed pulses with the ideal dipole and 325.5 with F = 10 dB.
  113 were missed. With two-ray alone (g) it expects 251.9, and its single fitted offset falls from
  8.2 to 5.9 dB.

The data favor some fill: the collar and the pooled set agree on about 10 dB. They do not pin it,
because tag B's steep excess is not an elevation effect alone (step 5) and tag A wants none. A floor
of 10 dB is a stand-in for a measurement, not an antenna model.

### 3. Swing (b)

Tables: `swing_bound.csv`, `swing_flight.csv`, `swing_hover.csv` and `swing_alignment.csv`.

- **Bound.** A 10-degree tilt in any direction can lower the gain toward the tag by 10 dB or more at
  0.3% of heard pulses and at none of the 397 deep fades, for the ideal dipole (by 3 dB at 2.6% and
  1.8%). At 20 degrees it is 1.7% and 1.3%. With F = 10 dB, none at 10 degrees. The median largest
  change at 10 degrees is 0.76 dB: most pulses are at low elevation, where the dipole's gain hardly
  changes with tilt.
- **The PX4 logs.** The three surveys' logs line up with the pulses to a median 0.53 to 0.64 m.
  Deep fades do not depend on the drone's tilt, its horizontal acceleration or their largest values
  over the 5 s before. Medians at deep fades and at the rest: tilt 7.3 against 7.4 degrees,
  acceleration 0.09 against 0.09 m/s^2. The only difference with a Mann-Whitney p below 0.05 is the
  5 s maximum tilt, 8.2 against 8.6 degrees (p = 0.02), with the deep fades at the smaller tilt.
- **Pendulum** (a diagnostic, nothing fitted). It is a 5.0 m pendulum (period 4.49 s), damping ratio 0.05
  (a guess), driven by the acceleration derived from PX4's estimated velocity. PX4's own logged
  acceleration fields were not usable: at 10 Hz they are vibration, a median 8.9 m/s^2 in steady flight.
  The pendulum's gain change is within 1 dB at 93% of survey pulses. It is below -3 dB at 18 pulses,
  2 of them deep fades. Residual on gain change: slope 0.50, rank correlation 0.03.
- **Hover pairs.** Of w4-1's hover pairs, 55 are on the surveys. Their measured difference does not
  follow the change in the pendulum's gain (rank correlation -0.07, p = 0.63), which is a median
  0.004 dB between the two pulses of a pair. Swing does not produce the 1.4 dB of pulse-to-pulse
  scatter w4-2 left unexplained.

### 4. Height near the ground (c)

Tables: `height_vertical.csv`, `height_semivariogram.csv`, `height_profile.csv` and
`height_deep.csv`. Figure: `height.png`.

Over the take-off climbs and the descents to land (18 segments and tags on the surveys and the range
line), the residual's quadratic trend with height spans 5 to 27 dB for tag A and 1 to 8 dB for tag B.
It is mostly higher near the ground: at the lowest fifth of each segment's heights the median residual
is up to +14 dB.

**Mostly a smooth trend, with some added scatter.** For pulse pairs less than 5 m apart horizontally
on one segment, the semivariogram rises with their height difference. On the surveys it is 17.7, 29.4,
36.1, 39.4 and 43.7 dB^2 at height differences of 0-5, 5-15, 15-30, 30-60 and 60-200 m. With each
segment's quadratic trend in height removed it is 17.4, 26.9, 28.1, 26.7 and 23.7 dB^2. That removes 76% of the
rise at the largest differences and 20% at 5 to 15 m. A running median in 10 m bins removes all of
it (16 to 18 dB^2), but it is flexible enough to take scatter too. The range line behaves the same way
(28 to 39 dB^2 raw, 12 to 24 with the trend removed). The deep-fade share by height above the tag's
ground has no clear pattern (`height_deep.csv`). The long-range flight's climb was used for the shape
only: 4.0 to 4.5 dB of trend over its climb and descent.

The correction used in the ranking takes out each segment's quadratic trend, fitted on those pulses
only. It is in-sample, and it touches only the pulses on the climbs and descents.

### 5. Direction term (d)

Tables: `direction_fit.csv` and `direction_carryover.csv`. The residual is fitted with the first and
second harmonics of the azimuth from the tag, per tag, above and below 60 degrees elevation.

- **Above 60 degrees, tag B's term is real.** It removes 70% of the variance in-sample (47 pulses).
  Fitted on two surveys and tested on the third, it removes 83% (300 ft) and 59% (400 ft); the 200 ft
  survey has only 5 steep pulses. The strongest direction is 16 degrees east of north, which matches
  the validation report's 10 dB north-south difference.
- **Below 60 degrees the term is small on the surveys.** It removes 6 to 7% in-sample and 1.5 to 7% on
  the held-out survey.
- **Large on the range line, in-sample only.** It removes 41% for tag B and 16% for tag A (deep-fade
  share 18.2% to 10.8% for B). The surveys' fit carries over to the range line by 4% for tag B. Along
  the range line's legs azimuth and distance move together, so this is partly the distance trend of step 1.
- **Tag A cannot be fitted.** The surveys heard it from 4 of 8 octants. Its harmonics extrapolate, and
  applied to the range line they make the variance about 10 times larger. Only cells covering at least 6
  octants are used as corrections: survey B both bands, the range line, the collar and the Ponui kiwi
  below 60 degrees (`remain_corrections.csv`).

### 6. What remains (e, f)

Tables: `remain_deep.csv`, `remain_slope.csv` and `remain_tail.csv`. Corrections applied: (a) F =
10 dB, (g) two-ray alone, (c) the climbs' trend, (d) the well-covered direction terms. Swing is not
applied because step 3 found nothing to correct.

- **Deep fades.** After the four corrections the share is 7.6% (313 pulses), against 7.6% from w4-1's
  fading model at the same pulses, from 9.6% before. Before, 54% were single and the rest came in runs.
  A single deep fade is one whose two neighbors, one pulse interval (about 1.5 s) either side, were heard
  and not deep. The fading model gives 76% single, and 82% would be single if deep fades were independent.
  After the corrections, 72% are single. On the range line the share of singles goes from 30% to 64%.
  So the excess deep fades were runs, a slow structure that the corrections remove, not an extra
  pulse-to-pulse tail.
- **Slope.** After the corrections it is 0.912, from 0.753; range line A goes from 0.518 to 0.831. An
  exact model with w4-1's fading, 1.7 dB of noise and w4-1's detection curve (the share heard against
  predicted SNR) gives 0.995 (seed sd 0.06). With w4-2's per-pulse detector curve it gives 0.965.
  So fading plus keeping only heard pulses (f) accounts for 0.005 to 0.035 of the 0.247 shortfall.
  The rest is model error: 0.21 to 0.24 before the corrections and 0.05 to 0.08 after.
- **The tail (e).** The measured semivariogram allows the pulse-to-pulse part a variance of 20.1 dB^2
  after the corrections (25.3 dB^2 at 5 to 20 m, 35.4 dB^2 at 80 to 160 m, 1.7 dB of noise, 80 m
  correlation). Nakagami-m with m from 0.5 to 1 has 31 to 93 dB^2, above the allowance, and gives
  7.2 to 17.8% deep fades. w4-1's Rician (K 0 dB) has 25.9 dB^2, also above it. Within the allowance,
  the deepest tails are Nakagami m = 1.5 (6.5%) and Rician K = 3 dB (6.6%), with shadowing set from
  the 80 to 160 m semivariogram. Both are 0.9 to 1.0 points short of the measured 7.6%. At equal
  variance Nakagami does no better than the Rician (-0.12 points), so (e) accounts for none of finding
  1. The remaining 1 point is what no fast-fading law in either family gives within the variance the
  data allow.

## How it was checked

- `python studies/rp2-1-residual-diagnosis/run.py --check` re-created all 32 tables and pattern files in
  a temporary folder and matched byte for byte (run twice, the second time after a run from an empty
  cache). Figures are re-drawn but not compared.
- `python -m pytest -m "not network"`: 670 passed, 5 deselected (the network tests), on this branch.
- Reproductions run every time, against uavrt_sim's own numbers: w4-1's predictions, w4-1's hover
  pairs, w4-2's slopes and w4-2's field comparison (step 0). The pattern-file route against the
  closed-form dipole (step 2). The PX4 time alignment against the pulses' positions (step 3).
- The block bootstrap follows w4-1's blocks. The best F, the fading simulation and the (c) trend are
  held at the full sample's in the ranking's bootstrap, so its intervals leave out their uncertainty.
  The best F's own spread is in `null_bootstrap.csv`.

Not checked:

- Whether the (c) and (d) corrections carry over beyond the pulses they were fitted on, apart from
  step 5's tests between flights.
- The pendulum's assumptions. The damping ratio is a guess, and there is no PX4 log for the range line,
  where most hover pairs are.
- How the simulated slope depends on the detection curve beyond the two curves tried.
- The distance trend's dependence on the blend's start and end, or on any other join between the
  models. That is the model change, and it is out of scope.

## What is open

- For tag A the distance trend cannot be fully separated from direction beyond 500 m: every pulse
  there is southwest of the tag.
- Tag B beyond 1 km and on the long-range flight favors P.1812 over two-ray, the opposite of tag A at
  500 to 1,000 m. A fix that simply drops P.1812 would make that worse.
- About 1 percentage point of deep fades remains, which no fast-fading law within the allowed variance
  reproduces.

## For the coordinator

1. **The ranking.** (g) first, (d) second, (c) third, then (a); (b), (e) and (f) are negligible (table
   above, `ranking.csv`).
2. **The first model change: how the near model (two-ray) and the far model (P.1812) are joined.** On
   clear paths for tag A, P.1812 predicts 4.5 to 8 dB more loss than two-ray from 300 to 1,000 m, and
   the data follow two-ray. Beyond 1 km the data follow P.1812 (tag B, and the long-range flight within
   its caveat). I would test a later blend (start and end further out) and a join that matches the two
   levels where both models are valid, on the range line and the long-range flight. The study's cached
   near and far losses at every pulse can evaluate either without new package code. Contract sections
   touched: 3 (the blend), 6 rule 4 (when to call the terrain model) and its blend defaults in section
   7's `propagation` keys, possibly 9 gap 1 (the surface wave, the coordinator's suggestion; nothing
   here isolates it), and 12, since results change for the same inputs.
3. **(d) belongs to the tag, not the model.** Tag B's steep, north-favoring term repeats across
   flights. It fits contract section 13's "not in this section" item, the tag's own direction-dependent
   loss, as a random per-tag term in uavrt_sim's simulation rather than a change to rf_prop.
4. **(c)** is a smooth error of the median model with height near the ground, at the climbs over the
   take-off point 250 m from the tags. A change there would be to the near model's low-height regime
   (section 6 rule 1 and section 9 gap 1); I would wait for the result of item 2.
5. **(a)**: if a fill is wanted before an NEC model exists, 10 dB fits the pooled data and the collar.
   It does not help findings 1 and 2.
6. **What uavrt_sim would rerun after item 2:** w4-1's fading fit (predictions, offsets and the three
   fitted values; with the corrections here the fitted shadowing would probably fall), w4-2's field
   comparison, the Cumbria validation report and its found-tag sections, and w5-1's fast replay (the
   range-line counts beyond 500 m).
7. **Branch base.** `origin/main` did not have the brief's commit (`dfcb75c`, local `main` only) when I
   started, so this branch is based on `865ab5b`. The two do not overlap.
8. **Contract.** Nothing in it needed changing for this study.

## For Michael

1. **A straight line flown both ways from a tag lying in the open**, at one height, out to 1 km on two
   opposite headings. It would separate the distance trend from direction, which the range line cannot
   do for tag A beyond 500 m.
2. **Hover directly over a tag at three or four heights**, with the whip as flown. That would measure
   the null's depth (finding 3) without tag B's direction term in the way. The primary set has no pulse
   within 5 degrees of straight overhead.
3. **The range line's 2 to 4 dB lower noise floor.** If you remember anything that differed on that
   flight (receiver warm-up, the channelizer resets at start), it decides whether the range line's
   absolute levels in step 1 can be trusted to those 2 to 4 dB.

## Coordinator's review (2026-12-18)

Accepted and merged. The offline tests pass on the branch (670, run in a clean checkout). An
independent check from uavrt_sim's files (w4-1's `predictions.csv.gz` joined to the validation
report's, heard pulses at least 6 m up, offsets per tag and flight kind) gives the same headline:
range line tag A beyond 500 m sits +9.7 dB above the default model and +3.4 dB above two-ray alone,
and P.1812 predicts a median 8.0 dB more loss than two-ray from 500 to 1,000 m. For tag B on the
range line at the same distances the two models differ by 0.2 dB.

That difference between the tags points at a cause the report does not test. Tag A sits in a
hollow: in the validation report's example profiles (`profiles.json`), the ground rises 1.2 to
1.8 m within 2 to 20 m of tag A, and in the 350 m example a point 20 m out is above the line from
the tag at 1 m to the drone. Tag B sits where the ground falls away. The far model is evaluated with
the transmitter raised to 1 m (contract section 6, rule 1), so that lip, a wavelength or two from
the tag, becomes a diffracting edge for P.1812, while the near model fits a tilted plane over the
same ground and sees no edge. The data follow the near model there. This was seen on four example
profiles only, none of them on the range line's southwest legs, so it is a hypothesis for the next
task, not a finding. "Clear paths" in step 1 and item 2 above should be read with it in mind: what
tag A's paths cross within the first few meters is not clear to P.1812.
