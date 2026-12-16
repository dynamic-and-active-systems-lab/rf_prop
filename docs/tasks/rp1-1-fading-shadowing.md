---
description: "Task rp1-1: fading and shadowing (Rician fast fading and a correlated shadowing field), built to contract section 13"
---

You are task rp1-1 (task id `rp1-1-fading-shadowing`) in `~/Developer/rf_prop`. Before anything else,
make your own worktree and branch, `rp1-1-fading-shadowing`, as `CLAUDE.md` describes under "Your branch
and folder", and work only there. Then read these, in order:

1. `CLAUDE.md`: how this repository is worked on, and the rules every task follows.
2. `docs/INTERFACES.md`, above all section 13 (the whole design, with its equations and the checks
   you must make), then sections 3, 4, 6 and 8.
3. `rf_prop/link.py`, `rf_prop/rng.py` and `rf_prop/geometry.py`: where your code meets the rest.
4. `~/Developer/uavrt/docs/WRITING_RULES.md`, for your report and docstrings.

## What this task is

The link model gives the median received power. Real pulses scatter around it by 5 to 7 dB, with
deep fades. This task adds that scatter as two random losses that depend only on the platform's
position: Rician fast fading and a spatially correlated shadowing field. Section 13 decides every
modeling choice; you implement it and show by tests that the code does what the section says. Do
not change the design. If something in it looks wrong or incomplete, say so under "For the
coordinator" and implement the section as written.

**You own** (besides your report, `docs/reports/rp1-1-fading-shadowing.md`): `rf_prop/fading.py`,
`tests/test_fading.py`, and these additions to `rf_prop/link.py`, nothing else in that file: the two
`LinkResult` fields `shadowing_db` and `fading_db` (default 0.0), the property
`LinkResult.faded_power_dbm`, and the method `Link.faded_power`. Everything else is read-only,
including `tests/test_contract.py` (the coordinator adds your signatures to it).

**Pre-approved package:** `scipy` (for the noncentral chi-square distribution and the
Kolmogorov-Smirnov test). Add it to `dependencies` in `pyproject.toml` and list it in your report.

## Do

1. `FadingField(scenario)` reads `scenario.fading` (a plain dict today), rejects unknown keys and
   missing required ones as section 13 says, and builds both fields for every transmitter, drawing
   from the two streams in the stated order and numbers. `enabled` false or no section: both
   methods return zeros of the broadcast shape.
2. `shadowing_db` and `fast_fading_db` as in section 13, vectorized over positions. Convert
   latitude and longitude to meters east and north (and amsl to up) from the site's reference
   point with `geometry`, as the rest of the package does.
3. Median normalization of the fast-fading loss: `G_median` for each K from the noncentral
   chi-square (K = -infinity: the exponential distribution). Compute it once per field.
4. `Link.faded_power`, the two fields and the property, so that `received_power` and every
   existing output stay exactly as they are.
5. Tests in `tests/test_fading.py`, one per item in section 13's list of checks, with tolerances
   chosen from the sampling error (say how). Use the sizes that keep `python -m pytest -m "not network"`
   under a minute; if a check needs more, mark it `slow` and say how to run it.
6. A short example in the report: the loss at a row of positions along a line for one seed, with
   the printed values, so Michael can see what the field looks like.

## Done when

The offline tests pass, including the existing contract test, and the report says for each check in
section 13 how it was made and what it found. Say plainly what was not checked.

## Report

Write `docs/reports/rp1-1-fading-shadowing.md` in the format `CLAUDE.md` gives, then commit, push and
open a draft pull request as `CLAUDE.md` says. Under "For the coordinator", give the signatures to
add to `tests/test_contract.py` and any doubt about section 13.

## Out of scope

The fit of K, the standard deviation and the correlation distance (uavrt_sim does that), the
direction-dependent loss, the viewer and maps (they keep drawing the median), and the command-line
tools.
