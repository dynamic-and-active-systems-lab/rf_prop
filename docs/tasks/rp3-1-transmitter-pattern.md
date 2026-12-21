---
description: "Task rp3-1: the transmitter pattern (a smooth, random, per-transmitter loss with direction), built to contract section 15"
---

You are task rp3-1 (task id `rp3-1-transmitter-pattern`) in `~/Developer/rf_prop`. Before anything
else, make your own worktree and branch, `rp3-1-transmitter-pattern`, as `CLAUDE.md` describes under
"Your branch and folder", and work only there. Then read these, in order:

1. `CLAUDE.md`: how this repository is worked on, and the rules every task follows.
2. `docs/INTERFACES.md`, section 15 (the whole design, its equations and the checks you must
   make), then sections 2 (angles), 3, 8 and 13 (fading, which this sits beside).
3. `rf_prop/fading.py`, `rf_prop/link.py`, `rf_prop/rng.py` and `rf_prop/scenario.py`: where your
   code meets the rest. `fading.py` is the model to follow for reading a scenario section and
   drawing per transmitter.
4. `~/Developer/uavrt/docs/WRITING_RULES.md`, for your report and docstrings.

## What this task is

A transmitter near the ground is stronger in some directions than others, because of what lies
next to it. Section 15 defines this as a smooth loss that depends on the azimuth and elevation
from the transmitter to the platform, drawn at random per transmitter, or given per transmitter.
You implement it and show by tests that the code does what the section says. Do not change the
design; if something in it looks wrong or incomplete, say so under "For the coordinator" and
implement the section as written.

**You own** (besides your report, `docs/reports/rp3-1-transmitter-pattern.md`):
`rf_prop/transmitter_pattern.py`, `tests/test_transmitter_pattern.py`, and these additions,
nothing else in those files:

- `rf_prop/link.py`: the `LinkResult` field `pattern_db` (default 0.0), its subtraction in
  `faded_power_dbm`, and filling it in `Link.faded_power`. If `received_power_batch` offers faded
  power, the same there; if it does not, say so and add nothing.
- `rf_prop/scenario.py`: reading the scenario-level `transmitter_pattern` section (kept as a dict,
  as `fading` is) and the per-transmitter block `pattern` (kept as given). Validation of their
  contents belongs in your module, as `FadingField` validates `fading`.
- `rf_prop/rng.py`: nothing, unless stream names are listed there (`tx_pattern/<transmitter id>`).
- `tests/data/scenarios/`: one example scenario with the section, if the examples show every key.

Everything else is read-only, including `tests/test_contract.py` (the coordinator adds your
signatures to it).

**No new packages.**

## Do

1. `TransmitterPattern(scenario)` reads and validates the section and the per-transmitter
   patterns, rejecting unknown keys, out-of-range values (harmonics 1 to 4; amplitudes at least 0;
   the band and taper as section 15 says), a transmitter's `measured` list whose order exceeds 4 or
   repeats, and an enabled transmitter with no `peak_to_peak_db` from its block or the section and
   no `measured` list (the message names the transmitter). Per-transmitter values override the
   section's. Not enabled, absent, or off for that transmitter: `pattern_db` returns zeros of the
   broadcast shape.
2. The draws from each transmitter's own stream `tx_pattern/<transmitter id>` exactly as section 15
   says (a fixed number per transmitter; none for a `measured` one), the scaling to the exact
   peak-to-peak on the 0.25-degree grid, and the elevation weight with its cos-squared tapers.
3. In `Link.faded_power`, always filling `pattern_db` (0.0 when off): the azimuth from the transmitter to the platform and the platform's
   elevation seen from the transmitter, from the geometry `LinkResult` already carries (say in your
   report exactly how you turned the receiver's angles around, and whether earth curvature matters
   at the ranges rf_prop covers).
4. Tests in `tests/test_transmitter_pattern.py`, one or more per item of section 15's list of
   checks, with tolerances chosen from the arithmetic (say how). Keep
   `python -m pytest -m "not network"` under a minute.
5. A short example in the report: one drawn pattern printed every 30 degrees at 30, 70, 85 and 90
   degrees elevation, so Michael can see the shape and the taper.

## Done when

The offline tests pass, including the existing contract test; the report says for each check in
section 15 how it was made and what it found, and plainly what was not checked. Every existing
result is bit for bit unchanged with the section absent (compare `received_power` and
`faded_power` at a few hundred positions before and after).

## Report

Write `docs/reports/rp3-1-transmitter-pattern.md` in the format `CLAUDE.md` gives, then commit,
push and open a draft pull request as `CLAUDE.md` says. Under "For the coordinator", give the
signatures to add to `tests/test_contract.py` and any doubt about section 15.

## Out of scope

Fitting the pattern to Cumbria tag B; the maps and the viewer (task rp3-3 adds the pattern to
maps); the parameter list (task rp3-2); the command-line tools.
