# Coordinator handoff: rf_prop

For the Claude chat session that coordinates rf_prop. Written on 2026-12-18 by the session that
coordinated both rf_prop and uavrt_sim, when Michael gave each repository its own coordinator.
Read this first, then the files it points to. Update it as items close.

## Read, in order

1. `CLAUDE.md`, `README.md`, `docs/INTERFACES.md` (the contract), `docs/PLAN.md`, `CHANGELOG.md`.
2. The field evidence behind the open physics questions, all in uavrt_sim (read-only to you;
   `~/Developer/uavrt_sim`): the Cumbria validation report
   (`validation/cumbria/report/report.html`, its Summary and Conclusions), and the reports of its
   tasks w4-1 (fading fit) and w4-2 (detection curves) in `docs/reports/`.
3. For the theory as Michael has it: uavrt_sim's `docs/booklet/` ("Signals from the Ground").
4. Task reports in `docs/reports/` here (rp1-1 to rp1-3) when work touches what they built.

## The job

- You coordinate rf_prop only (`CLAUDE.md` defines the role): the contract, the plan, the shared
  code, the task briefs (task ids `rp…`), reviews of every task, releases. You do not change
  uavrt_sim or any other repository.
- **Users of rf_prop**, each with its own coordinator session, which you cannot see:
  - **uavrt_sim** (UAV-RT's simulator and field validation), pinned to v0.4.0. Its coordinator
    moves its pin, only after rerunning its validation and its fast replay of the Cumbria flights
    (`validation/fast_replay/replay.py`) and refitting w4-1's fading. It asked (2026-12-18) that the
    CHANGELOG entry of any model change list which predictions move, and by how much, at 0.5 to
    2.2 km ground distance.
  - **The localization project** (locates a transmitter from received power), pinned to a tag. It
    asked for the batched link call, the shadowing covariance and the edge cases (contract section
    14, v0.2.0) and for speed (`workers`, v0.3.0). An approximate far model (`far_model="fast"`, at
    most 0.5 dB RMS and 1 dB anywhere, by their terms) is not built: only if they say workers are not
    fast enough.
- **Requests** from users reach you through Michael as written notes, and you answer with a message
  he relays (keep it self-contained: version, what changed, what to call). A request that would
  change the contract gets a contract section first, then a task brief.
- **Releases:** set `version` in `pyproject.toml`, give the CHANGELOG entry a version heading, add
  the row to the plan's "Released" table, then give Michael the tag command
  (`git tag -a vX.Y.Z -m "..." && git push origin vX.Y.Z`). Every CHANGELOG entry says whether any
  result changed for the same inputs, by how much and why. Tell Michael which users should hear of
  the release.

## Next: improving the model from the field evidence (Michael, 2026-12-18)

Michael wants the next RF work to improve the model where the field data shows it falls short.
uavrt_sim holds the evidence; the decisions and the code are yours. Four findings, none acted on:

1. **Deep fades are underpredicted.** With the fitted fading (K 0 dB, sigma 3.6 dB, correlation
   distance 80 m), the model gives about half the measured share of pulses more than 10 dB below the
   median on the Cumbria range line and at the Ponui kiwi CH19, and no setting matches the low tail
   and the 5 to 20 m correlation together (w4-1 report, item 7). Candidates, in the plan's "Deep
   fades" row: a fast-fading law with a heavier low tail (Nakagami-m with m below 1, or K varying
   with place); the hanging antenna swinging into its null; shadowing that changes with height near
   the ground; a per-transmitter direction-dependent term (tag B's 10 dB, now inside the fitted sigma).
2. **Predictions are pessimistic for weak signals.** Among heard pulses, the measured level rises
   only 0.52 to 0.95 dB per dB of predicted level, and far fewer weak pulses were missed than the
   model plus fading expects (113 against 323) (w4-2 report, item 6). Partly the regression effect of
   prediction error independent of the truth; how much is model bias is not known.
3. **The null overhead is shallower than the ideal dipole's** (validation report). The plan's
   "hanging antenna" row: a NEC model of the whip with its coax and chokes, as a pattern file, and the
   swing from flight logs.
4. **The 1.4 dB pulse-to-pulse scatter** that is not the detector's (w4-2, item 4) is the tag's or
   the antenna's; uavrt_sim plans to put it in its tag signal model, not here, unless the antenna
   swing explains it.

A sensible order: a diagnosis task first, reading uavrt_sim's data read-only, to rank the causes
with numbers before any model changes; then one model change at a time, each released with its
changed results listed. A model change moves uavrt_sim's numbers and its fitted fading values, so
tell its coordinator (through Michael) what to rerun and refit.

**Status, 2026-12-18:** Michael said go. The diagnosis is task rp2-1
(`docs/tasks/rp2-1-residual-diagnosis.md`, command `/rp2-1`), committed to `main`; it writes its
code in `studies/` (the exception to "nothing project-specific", now in `CLAUDE.md`). When its
report is in, review it and write the brief for the first model change it points to.
Later the same day uavrt_sim's fast replay (its task w5-1) showed the prediction falling too fast
beyond about 500 m; an addendum adding that as cause (g) is at the end of the brief, and Michael
pasted it into the running task.

**Status, later 2026-12-18:** rp2-1 is merged with a coordinator's review at the end of its report.
The proposed next step is in the plan's row "Next model change: how the far model meets the near
model": a study task first, then one package change. Waiting for Michael's go.

Michael's concern (2026-12-18): do not overfit the far-range fix to Cumbria's one range-line leg.
Agreed approach: decide the join from the models' validity (why P.1812 and two-ray differ by 8 dB on
tag A's paths and 0.2 dB on tag B's), write the rule before comparing with field data, judge it on
held-out sets, and keep the default unless they improve.

**A held-out far-range set** (2026-12-18): Don Gagne's Zimbabwe painted-dog trip, in Michael's
OneDrive `FLIGHT_TESTING_DATA/2026-11-Dons_PDC_Testing/` (read-only to tasks). Useful part: "Nov-9
Afternoon - Test Collar Range Testing", a stationary test collar (146.818 MHz) at a known position,
the drone hovering 122 m above ground at 2.74, 3.78, 4.42, 5.40 and 6.34 km on one line, Airspy HF+,
a Telonics RA-2AHS two-element Yagi rotated through 8 headings, IQ saved per heading. Level (fold SNR
plus noise density) falls 31 dB per decade, 29 to 35 after correcting for the Yagi's pattern
(MavlinkTagController2 `controller/AntennaPattern.cpp`, main 37082ff: azimuth only, measured at 19
degrees below the horizon) and the -11 degree heading bias; two-ray falls about 40. Limits: slope
only (collar power and receiver calibration unknown); flown outward in time order, and the same
collar read 8 to 13 dB weaker from the same spot in other sessions, so time and distance are mixed;
collar height on its bush not recorded; no PX4 logs in the dump. Michael emailed Don (2026-12-18)
about the collar's position, height and handling. The dog runs are not usable for propagation.

**Don's answer, 2026-12-19:** the test collar hung on a bush about 0.9 m (3 ft) above the ground,
and was taken down and put back each day. So the Nov-9 afternoon line (all one day) is one
placement, and Nov-8's 13 dB shortfall from the same distance fits a different hanging. The Nov-9
morning's 8 dB shortfall from the same spot does not (same day, no ferrites, a noise floor 7 dB
higher): either the collar was also moved between morning and afternoon, or the interference
biased the morning's levels. Not yet asked. At 0.9 m
the collar is at P.1812's own 1 m floor, so on that line P.1812 runs almost without contract
section 6 rule 1's raise and two-ray correction: a direct test of the far model itself, separate
from the near-ground handling suspected at Cumbria. Two-ray's breakpoint there is about 220 m, so
the whole line is in its 40 dB per decade regime; measured is about 30.

**Decision, 2026-12-19:** beyond 500 m is listed as a known limitation (contract section 9, gap 8);
the far-model study is deferred until Don's answers or a designed field test. uavrt_sim may build
on v0.4.0 as the draft model now.

## Other open work (details in `docs/PLAN.md`)

- **Altitude levels from the ground up.** Michael wants levels from the lowest ground to a fixed
  height above the highest, with points below the ground left blank (2026-12-17). rp1-3 built
  levels above a reference; today he gets this with `--reference-amsl-m 0 --heights-m 10,20,...,280`.
  An option that makes those levels itself (every so many meters from the lowest ground on the
  grid up to a set height above the highest) was offered and is a small task.
- **Viewer:** labels of transmitters at the same spot overlap (seen in Michael's screenshot of the
  Ponui planning scenario, two tags at one point); the generic point layer; default heights.
- **LINZ imagery:** the attribution page refused automated reading in rp1-3; Michael was asked to
  read it in a browser. He ran the first real download with his key on 2026-12-18; whether the
  imagery showed correctly was not yet confirmed.
- Signal file schema 2, link speedups, and a public `terrain` method that returns NaN for uncovered
  points (rp1-3 calls `Dem._lookup`).
- **The setup-and-run page** (Michael, 2026-12-21): briefs rp3-1 (transmitter pattern, contract
  section 15), rp3-2 (parameter list) and rp3-3 (`rf-prop ui`). The direction term moved from
  uavrt_sim to rf_prop the same day; uavrt_sim agreed, dropped its own from task w5-3, and asked for
  six changes, all made in section 15. The three run as one batch, `/rp3-batch`
  (`docs/tasks/rp3-batch.md`), on stacked branches (rp3-2 on rp3-1, rp3-3 on rp3-2), so in the
  batch rp3-2 includes section 15's keys itself. Review and merge in order, then add rp3-1's
  signatures to the contract test. After rp3-1's release, tell uavrt_sim (it will take
  `pattern_db` through `Link.faded_power` and drop its own `direction` key). Progress file and
  status line: `.claude/batch_status.py`; `.claude/settings.local.json` on Michael's Mac (not
  tracked) points the status line at it.

## Michael

- PI of UAV-RT. A mechanical engineer with a PhD in dynamics and controls, not trained in RF:
  explain radio in controls terms. He reads most replies on his phone: lead with the answer, keep
  it short. Writing rules: the hub's `docs/WRITING_RULES.md` (`~/Developer/uavrt/`).
- He runs tasks himself in Claude Code on his Mac (`/rp1-3` and so on) and tells you when one is
  done. He often runs several Claude sessions at once; when he asks what something is, answer
  briefly from the start.
- **Coordinator changes go straight to `main`** in his Mac checkout through the device shell: no
  branch, no pull request (decided 2026-12-15). Write the commit messages and do any merges
  yourself; he pushes. Push before he starts a task, because tasks branch from `origin/main`. No CI:
  it uses his GitHub minutes.

## Tools and limits learned the hard way

- **The device shell** (a Linux VM on his Mac, `~/Developer` connected) has no SSH, so pushes are
  his. Calls stop after about 3 minutes and background jobs die with the call: anything longer
  (the uavrt_sim validation rerun, about 14 minutes) is his to run, from commands you give.
- **Deletion permission** in `~/Developer` must be granted again in each session, and after long
  pauses. Without it git cannot replace files or remove its locks: a merge stops halfway and leaves
  `.git/*.lock` files. Ask for it (device_request_delete_permission) before the first merge.
  After a failure: check the lock times are your own, remove them, `git am --abort` or
  `git merge --abort`, delete untracked files the half-merge created (check they match the branch
  first), then redo.
- **`origin/main` in his checkout is stale** (the VM cannot fetch over his SSH remote). Fetch over
  HTTPS: `git fetch https://github.com/dynamic-and-active-systems-lab/rf_prop.git <branch>`, and use
  `git ls-remote` over HTTPS to see what is really on GitHub.
- **Worktrees** made on the Mac have `.git` files that do not resolve in the VM; use
  `git -C ~/Developer/rf_prop ...` or set `GIT_DIR`/`GIT_WORK_TREE`.
- **Git identity** in the VM is unset: commit with `git -c user.name=Claude -c user.email=noreply@anthropic.com`.
- **Reviewing:** clone the public repository in the cloud session, check out the task's pushed
  branch, run `python -m pytest -m "not network"` in a venv there, and make coordinator edits on
  top. Move them to the Mac as a patch (write it under `/mnt/user-data/outputs/`, copy it with
  device_commit_files, `git am` it), then check that `git rev-parse HEAD^{tree}` on the Mac equals
  the tree you tested.
- **Lidar is only on the Mac** (`~/uavrt_sim_data`, 600 MB). Staging it to the cloud is far too
  slow; checks that need it run on the Mac, by Michael.
- **Other files you did not make:** `AGENTS.md` and `.agents/` appeared untracked in both checkouts
  on 2026-12-18, from something else; leave them.
