---
description: "Task rp3-3: rf-prop ui, a local page to set up a scenario from the parameter list, switch parts of the model on and off, run a point probe, a section or a volume with a progress bar, and open the result in the viewer"
---

You are task rp3-3 (task id `rp3-3-setup-and-run-page`) in `~/Developer/rf_prop`. **Start only after
tasks rp3-1 (transmitter pattern) and rp3-2 (parameter list) are merged into `main`**, or, in the
batch (`docs/tasks/rp3-batch.md`), from rp3-2's branch as the batch says. Before anything else, make
your own worktree and branch, `rp3-3-setup-and-run-page`, as `CLAUDE.md` describes under "Your
branch and folder" (or as the batch says), and work only there. Then read these, in order:

1. `CLAUDE.md`: how this repository is worked on, and the rules every task follows.
2. `docs/INTERFACES.md`: section 7 (scenario and site files; signal volume and section files),
   section 9 gap 8 (the validated range), sections 13 and 15 (the random terms; section 15's
   "Maps" paragraph is yours).
3. `rf_prop/parameters.py` (the list this page is built from) and the reports of rp3-1 and rp3-2.
4. `rf_prop/maps/` (volume, section, their command and their `_progress`), `rf_prop/viz/` (the
   offline viewer and how it is built), `rf_prop/link.py`, `rf_prop/cli.py`.
5. `~/Developer/uavrt/docs/WRITING_RULES.md`, for every word on the page and your report.

## What this task is

Michael wants to learn what each part of the model does by changing it and seeing the result. He
asked (2026-12-21) for a page that lists every setting with where its value comes from, has a
control for each and on/off switches for the optional parts, and runs the model, with a status
bar so he knows how long a run is taking. The difference between two runs comes later; not here.

The existing viewer is one offline HTML file whose security policy forbids every network request,
so that it works in the field. Keep it that way. The setup page is a separate, small local program:
`rf-prop ui` starts a web server on the Mac, on 127.0.0.1 only, and opens the page in the browser.
It runs rf_prop itself and hands results to the viewer.

**You own** (besides your report, `docs/reports/rp3-3-setup-and-run-page.md`, and screenshots in
`docs/reports/rp3-3-setup-and-run-page/`): the new package `rf_prop/ui/` (server, page, its
script and style), `tests/test_ui.py`, the `ui` entry in `rf_prop/cli.py`'s command table, and
these additions in `rf_prop/maps/`, nothing else there: an optional progress callback for
`compute_volume` and `compute_section` (fraction done), an optional cancel check, and the option
of section 15's "Maps" paragraph (include shadowing and the transmitter pattern, never fast
fading; record them in the file's attribute `random_terms`). With none of these used, every output
is bit for bit what it was. Everything else is read-only.

**Packages:** the Python standard library for the server (`http.server`, `threading` or
`multiprocessing`, `json`). No web framework and nothing loaded from the internet at run time: the
page must work with no network, like the viewer.

## Do

1. **The settings.** One section per group of the parameter list. For each setting: its label, a
   control by kind (number with unit, choice, switch, file path, list of transmitters), its
   default or suggested value, and a badge for its source (Standard, Fitted, Chosen, Yours,
   Unknown) with the source detail on click or hover. Optional parts (cover, path clutter,
   fading, transmitter pattern, a pattern file for the antenna) get an on/off switch that greys out
   their settings. A short note at the top states the validated range (section 9 gap 8) in plain
   words.
2. **Files.** Load a scenario (and its site) from disk, edit, save as YAML that the loader reads
   back unchanged. Check by loading through `scenario.load_scenario`; show the loader's errors
   beside the setting they name. Never write over a file without asking on the page.
3. **Run.** Choose one of three, each with its own few inputs:
   - **Point probe:** a transmitter and a platform position (latitude, longitude, height above
     ground or altitude). Shows every part of the link budget from `LinkResult` as a table: EIRP,
     polarization, near loss, far loss, blend weight, antenna gain, cover loss, cable loss, median
     received power, shadowing, fast fading, transmitter pattern, faded power, and the distance,
     elevation and azimuth. Instant.
   - **Section:** a transmitter, a direction or end point, heights or altitudes; the existing
     section computation.
   - **Volume:** the existing volume computation, with its spacing, heights and levels options.
   Sections and volumes may include the smooth random terms (the "Maps" option) by a switch.
4. **The status bar.** Runs go in the background (a separate process, so the page stays live and a
   run can be cancelled). The page shows a bar with the fraction done, the time elapsed and an
   estimate of the time left from the rate so far, updated at least every two seconds, and a Cancel
   button that stops the run and leaves no partial result file. The probe shows a spinner only.
5. **Results.** Section and volume runs write their files where `rf-prop volume` and `section`
   already do (`data_dir()/runs/...`), then build the viewer page for them and open it in a new
   tab; the probe's table stays on the setup page. Keep a list of this session's runs with their
   settings, so Michael can reopen one.
6. **Tests** in `tests/test_ui.py`: the page lists every entry of the parameter list; a scenario
   saved from the page loads back equal; the server answers only on 127.0.0.1; a probe through the
   server equals `Link.faded_power` called directly; progress reaches 1 and cancel leaves no file
   (on a tiny synthetic site); the maps additions leave existing outputs bit for bit unchanged.
   Keep `python -m pytest -m "not network"` under about two minutes.
7. **Look at it.** Run it on Michael's Mac against `tests/data` and a real site, take screenshots
   of the settings, a probe, a run in progress and a finished run, and put them in the report.

## Done when

`rf-prop ui` opens the page; every setting is on it with its source; a probe, a section and a
volume run from it, with the status bar and cancel working; results open in the viewer; the
offline tests pass; the report says what was checked and how, and plainly what was not.

## Report

Write `docs/reports/rp3-3-setup-and-run-page.md` in the format `CLAUDE.md` gives, with the
screenshots, then commit, push and open a draft pull request as `CLAUDE.md` says. Under "For the
coordinator": anything in the contract the page needed and did not have, and any setting whose
description confused you.

## Out of scope

The difference between two runs; changing any model or default; changes to the viewer beyond
opening a file it already reads (if the viewer must show `random_terms`, a one-line label is
enough); anything that reaches the network other than what `prefetch` already does.
