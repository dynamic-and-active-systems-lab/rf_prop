---
description: "Task rp1-2: batched link call, shadowing covariance, outside-terrain error and null floor (contract section 14)"
---

You are task rp1-2 (task id `rp1-2-batch-link`) in `~/Developer/rf_prop`. Before anything else, make
your own worktree and branch, `rp1-2-batch-link`, as `CLAUDE.md` describes under "Your branch and
folder", and work only there. Then read these, in order:

1. `CLAUDE.md`: how this repository is worked on, and the rules every task follows.
2. `docs/INTERFACES.md`, above all section 14 (what to build, with every signature and rule), then
   sections 3, 4 and 6 (the link and its nine rules), 13 (fading), and `CHANGELOG.md`.
3. `rf_prop/link.py`, `rf_prop/terrain.py`, `rf_prop/tworay.py`, `rf_prop/blend.py`,
   `rf_prop/terrain_model.py` and `rf_prop/fading.py`: the code you build on, and
   `docs/reports/rp1-1-fading-shadowing.md` for how the last task here was reported.
4. `~/Developer/uavrt/docs/WRITING_RULES.md`, for your report and docstrings.

## What this task is

A project that locates a transmitter from the power a platform receives evaluates the link model for
thousands of candidate transmitter positions against a few platform positions. Today that is a loop
over `Link.received_power`, which takes 0.6 ms near and about 2 ms far on a small synthetic site (the
coordinator's measurement), so 100 by 100 candidates take 6 to 20 s. Section 14 asks for one call that
does it much faster, with the same numbers, and for three smaller things the project needs. Section 14
decides the design; you implement it. If something in it is wrong or unclear, say so under "For the
coordinator" and implement it as written.

**You own** (besides your report, `docs/reports/rp1-2-batch-link.md`): `rf_prop/link.py` (the
`BatchResult` class and `Link.received_power_batch`, plus whatever helper functions you need; the
existing `received_power` must keep its behavior and signature), `rf_prop/terrain.py` (only
`OutsideTerrainError` and the places that raise `ValueError` for uncovered positions),
`rf_prop/fading.py` (only the covariance functions and `k_factor_db: .inf`), `rf_prop/__init__.py` (only
`__version__`), and new test files `tests/test_link_batch.py` and `tests/test_fading_covariance.py`. Everything
else is read-only, including `tests/test_contract.py` and `tests/test_fading.py` (the coordinator updates
the first from your report).

**Pre-approved packages:** none. If you want one (numba, say), ask under "For the coordinator" and do not
add it.

## Do

1. **Profile first.** Before changing anything, profile `received_power` on two sites (the synthetic
   flat site in `tests/test_link.py`, and the Graythwaite lidar site in `~/uavrt_sim_data`, if present) and
   say where the time goes: elevation reads, profile building, the far model, the near model. The
   batch's design follows from that, and the report shows the table.
2. **The batch call** as in section 14. Check every value against `received_power` pair by pair on a
   random sample (at least 500 pairs, covering near, blend and far distances, both antennas in
   `tests/test_link.py`, a sloped site, with and without `path_clutter`, a transmitter under a `cover`, and
   straight above a transmitter), to within the tolerance in section 14.
3. **Speed.** Report the time for 100 by 100 transmitter positions against one platform position, and
   against 10 platform positions, on both sites, with the share of pairs that used the far model.
   Make it as fast as you can without changing a number. If the far model dominates and the target of
   well under a second cannot be met, say so with the timings and list the options (and what each
   would change), and stop there: do not implement an approximation.
4. **`null_floor_dbm` and `at_floor`**, and **`OutsideTerrainError`** with `outside="raise"` and `"mask"`,
   as in section 14. `received_power` raises the new error too (it is a `ValueError`; existing tests
   must still pass unchanged).
5. **Shadowing covariance:** the three functions in section 14. Test against the exponential formula,
   against symmetry and positive semidefiniteness (smallest eigenvalue not below -1e-9 times the
   largest), and against the sample covariance of `FadingField.shadowing_db` over many seeds at a
   small set of positions, with tolerances taken from the sampling error and stated.
6. **`k_factor_db: .inf`** and **`rf_prop.__version__`** (from the installed package's metadata).

## Done when

The offline tests pass, including `tests/test_contract.py`, with no existing test changed; every
check above is made by a test (the speed measurement is a script whose output goes in the report, not
a test); and the report says plainly what was not checked.

## Report

Write `docs/reports/rp1-2-batch-link.md` in the format `CLAUDE.md` gives, then commit, push and open a
draft pull request as `CLAUDE.md` says. Under "For the coordinator", give the signatures to add to
`tests/test_contract.py` and say whether any result changed for the same inputs (it must not).

## Out of scope

Approximations that change numbers, batching the fading, the viewer and maps, the command-line tools,
and the fit of the fading values (uavrt_sim).
