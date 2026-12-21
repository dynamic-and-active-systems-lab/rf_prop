---
description: "Task rp3-2: one machine-readable list of every rf_prop setting, with its unit, default, range and where its value comes from, kept in step with the scenario loader"
---

You are task rp3-2 (task id `rp3-2-parameter-list`) in `~/Developer/rf_prop`. Before anything
else, make your own worktree and branch, `rp3-2-parameter-list`, as `CLAUDE.md` describes under
"Your branch and folder", and work only there. Then read these, in order:

1. `CLAUDE.md`: how this repository is worked on, and the rules every task follows.
2. `docs/INTERFACES.md`: sections 1 (units and names), 6 (the link's rules, which decide several
   defaults), 7 ("Scenario and site files"), 9 (known gaps, above all gap 8, the validated range)
   and 13 (fading).
3. `rf_prop/scenario.py` (every key the loaders accept, with defaults), `rf_prop/types.py`,
   `rf_prop/fading.py`, `rf_prop/cover.py`, and the example files in `tests/data/scenarios/` and
   `tests/data/sites/`.
4. In uavrt_sim (`~/Developer/uavrt_sim`, read-only): the report of task w4-1, the fading fit
   (`docs/reports/w4-1-fading-fit.md`), for the fitted fading values and their ranges.
5. `~/Developer/uavrt/docs/WRITING_RULES.md`, for your report and every description you write.

## What this task is

Michael wants a page where he sets up a scenario, changes one setting, runs it and sees what
changed (task rp3-3 builds it). That page, and Michael reading it, need to know for every setting:
what it means, its unit, its default, what values it may take, and **where its value comes from**.
Today that knowledge is spread over the loader, the contract and the reports. This task gathers it
into one list in code, which the page is built from and which a test keeps in step with the loader.

**You own** (besides your report, `docs/reports/rp3-2-parameter-list.md`): `rf_prop/parameters.py`,
`tests/test_parameters.py`, and a new command `rf-prop params` (the subcommand's module and its
entry in `rf_prop/cli.py`'s command table, nothing else there). Everything else is read-only.

**No new packages.**

## Do

1. In `rf_prop/parameters.py`, one entry per setting a scenario or site file can hold, scenario
   and site alike, nested keys by their dotted path (`receiver.antenna.pattern`,
   `propagation.blend_start_m`, `fading.k_factor_db`, a transmitter's `cover.canopy_height_m`).
   Each entry gives:
   - `path`, `group` (for the page: site and terrain, transmitters, receiver and antenna,
     propagation, cover, polarization, fading and shadowing, and so on), `label` (plain words) and
     `description` (one or two sentences a non-specialist can follow);
   - `kind` (number, integer, text, choice, switch, list, file path), `unit` (from the name's
     suffix, section 1), `choices`, `minimum`, `maximum`, `default` (or none);
   - `required` and, for settings inside an optional section, the switch that turns the section
     on (`fading.enabled`);
   - `source`: one of `standard` (a published model or ITU recommendation fixes it),
     `fitted` (from field data, with the fit named), `chosen` (picked by the project, not fitted),
     `user` (the scenario's to set: a transmitter's position, its power, a vegetation description),
     or `unknown` (no good value exists yet);
   - `source_detail`: the reference, the fit, or the decision, in words (for example
     "ITU-R P.527-6 ground constants for the site's ground type", "task w4-1, Cumbria, 3,019 pulses;
     an upper bound", "chosen 2026-12-06; under review, contract section 9 gap 8");
   - `suggested`: a value to start from where there is no default, with its source (the fitted
     fading values, for instance), and `suggested_range` where a fit gave one (w4-1's 95% ranges).
2. Contract section 15's keys (the scenario section `transmitter_pattern` and a transmitter's
   `pattern` block): if your branch contains task rp3-1's work (in the batch, `docs/tasks/rp3-batch.md`,
   it does), include them like every other key. If it does not, leave them out and say in your
   report which entries the coordinator will need to add.
3. `tests/test_parameters.py`: every key the scenario and site loaders accept is in the list, and
   every entry in the list is a key they accept (walk the loaders' accepted keys; if the loader
   offers no way to list them, build the check from loading files that use each key, and say
   which way you took); every default in the list equals the loader's; every `minimum` and
   `maximum` is enforced by the loader or marked as advisory; every entry has a `source` and a
   `source_detail`.
4. `rf-prop params`: prints the list as a Markdown table grouped by `group` (path, label, unit,
   default or suggested value, source), and `--json` for the whole list. Put the Markdown output in
   your report.

## Done when

The offline tests pass; `rf-prop params` prints the table; every setting the loaders accept is in
it with a source; the report lists each setting whose source you were unsure of and why.

## Report

Write `docs/reports/rp3-2-parameter-list.md` in the format `CLAUDE.md` gives, then commit, push
and open a draft pull request as `CLAUDE.md` says. Under "For the coordinator": the entries to add
for section 15, any setting whose value you think is wrong or unexplained, and anything the
contract should say about the list.

## Out of scope

Changing any default, any loader or any model; the page itself (task rp3-3).
