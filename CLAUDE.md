# rf_prop: instructions for any agent working here

The radio propagation model (terrain, ground reflection, antennas, maps, viewer), split out of
uavrt_sim on 2026-12-15 so other projects can use it. `README.md` says what it computes;
`docs/INTERFACES.md` is the contract. This file says how to work in this repository. It applies
to Claude Code, Codex, Copilot, Cursor or a person.

## Who depends on this

uavrt_sim (github.com/dynamic-and-active-systems-lab/uavrt_sim, public) depends on rf_prop,
pinned to a release tag, and so will other projects of the lab. This repository is public. That
makes two rules stricter here than in uavrt_sim:

- **The contract is a promise to other repositories.** Anything `docs/INTERFACES.md` or
  `tests/test_contract.py` names is public. Do not change it in a task; if it must change, say so
  under "For the coordinator" in your report. A breaking change needs a new major version and a
  matching change in uavrt_sim (contract section 12).
- **Same inputs, same numbers.** uavrt_sim's validation against field data is checked against
  this code's output. Say in your report if any result changes for the same inputs, by how much,
  and why.

## How the work is organized

The **coordinator** is a Claude chat session that Michael Shafer (the PI) talks to. Since
2026-12-18 rf_prop has its own, separate from uavrt_sim's; it starts from `docs/HANDOFF.md`. It
owns the contract, the shared code (`types.py`, `rng.py`, `scenario.py`, `blend.py`, `link.py`,
`cover.py`, `cli.py`), the plan, the task briefs and the releases, reviews every task's work and
merges it into `main`. Projects that use rf_prop ask for changes through Michael, as written notes.

**Coordinator changes** (the contract, the plan, the briefs, shared code, this file) are committed
straight to `main` in Michael's checkout, with no pull request and no branch (decided 2026-12-15).
The coordinator's cloud session cannot push over his remotes, so it commits through the device
shell and says when `main` is ready; Michael pushes. Push before starting a task, because tasks
branch from `origin/main`. Tasks still work on their own branch and worktree and end with a
draft pull request, as under "Finishing".

A **task** is one Claude Code run started from a
brief in `docs/tasks/`, with no memory of other conversations.

## Your branch and folder

Never work in `~/Developer/rf_prop` itself. First thing, make your own worktree:

```bash
cd ~/Developer/rf_prop
git fetch origin
git worktree add ~/Developer/rf_prop_worktrees/<task id> -b <task id> origin/main
cd ~/Developer/rf_prop_worktrees/<task id>
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e '.[test]'
python -m pytest -m "not network"
```

Use Python 3.10 or later (on Michael's Mac, `python3.12`). Give the venv its own folder per
worktree. Large terrain data is shared in `$RF_PROP_DATA`, or `~/uavrt_sim_data` where that
already exists (`scenario.data_dir()`).

## Rules

1. **Touch only the files your brief says you own,** plus your report and `dependencies` in
   `pyproject.toml` for packages your brief pre-approves. Everything else is read-only to you.
2. **Follow `docs/INTERFACES.md` exactly.** Every number carries its unit in its name.
3. **Keep `python -m pytest -m "not network"` passing**, including `tests/test_contract.py`.
4. **Use established models and published reference data.** This project does not invent
   propagation physics. Every formula cites its source (document, edition, equation number).
5. **Never claim something was checked unless a test checks it.** Say how each result was
   verified, and say plainly when it was not.
6. **Nothing project-specific.** No tags, pulses, receivers' digital units or flight software
   here; those belong to the project that uses rf_prop. Generic words: transmitter, receiver,
   platform. The one exception is `studies/<task id>/`: a study of the model against another
   project's field data, outside the package. Project words are allowed there, it reads the other
   project's files where they are, and nothing in `rf_prop/` or `tests/` may import from it.
7. **Git:** commit only your own files, with `git add <your paths>`. Never push to `main`, never
   merge, never force-push.

## Finishing

1. Run the offline tests and make sure they pass.
2. Write your report, `docs/reports/<task id>.md`: what you did, how it was checked, what is
   open, and "For the coordinator".
3. Commit, push your branch, and open a draft pull request with the report as its body.

## Writing

Everything written for a person to read follows the UAV-RT hub's writing rules,
`~/Developer/uavrt/docs/WRITING_RULES.md`: lead with the result, define any shorthand, never use
an identifier on its own, say how a claim was verified, American spelling.
