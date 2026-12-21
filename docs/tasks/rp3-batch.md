---
description: "Batch rp3: tasks rp3-1, rp3-2 and rp3-3 in sequence, each in a fresh subagent on a branch stacked on the one before, with a status bar for the batch and one per task"
---

You are running batch rp3 in `~/Developer/rf_prop`: three tasks in a row, which together give
Michael a page to set up and run the model (see `docs/PLAN.md`, the row "Setup-and-run page").
You coordinate the batch; each task's own work is done by a subagent. Read `CLAUDE.md` first and
follow it, with the batch's exceptions below.

## The tasks, in order

| Task | Brief | Branch, made from | Draft pull request into | Steps |
|---|---|---|---|---|
| rp3-1 | `docs/tasks/rp3-1-transmitter-pattern.md` | `rp3-1-transmitter-pattern` from `origin/main` | `main` | 7 |
| rp3-2 | `docs/tasks/rp3-2-parameter-list.md` | `rp3-2-parameter-list` from `rp3-1-transmitter-pattern` | `rp3-1-transmitter-pattern` | 7 |
| rp3-3 | `docs/tasks/rp3-3-setup-and-run-page.md` | `rp3-3-setup-and-run-page` from `rp3-2-parameter-list` | `rp3-2-parameter-list` | 9 |

Each task's worktree goes in `~/Developer/rf_prop_worktrees/<task id>`, as `CLAUDE.md` says, but
made from the branch in the table (`git worktree add ~/Developer/rf_prop_worktrees/<task id> -b
<branch> <made from>`). So rp3-2 sees rp3-1's work and rp3-3 sees both, and each pull request
shows only its own task's changes. **Nothing is merged into `main`, and no task merges anything**;
the coordinator reviews and merges the three in order afterwards.

## Status bars

Michael wants to see how far the batch and each task have got. Three ways, all kept current:

1. **The state file**, through `.claude/batch_status.py` in the main checkout (run it with
   `python3 ~/Developer/rf_prop/.claude/batch_status.py ...` from any worktree; it always writes
   `~/Developer/rf_prop/.claude/batch-status.json`, which git ignores). At the start:

   ```bash
   python3 ~/Developer/rf_prop/.claude/batch_status.py init rp3 \
     "rp3-1:7:transmitter pattern" "rp3-2:7:parameter list" "rp3-3:9:setup-and-run page"
   ```

   Then `step <task id> <n> <words>` at the start of every step below, `done <task id>` when a task
   is accepted, `fail <task id> <words>` if it stops. Every call prints all the bars.
2. **Claude Code's status line** shows the batch bar and the current task's bar from that file
   (set up in `.claude/settings.local.json` on Michael's Mac; nothing for you to do).
3. **In the chat:** at the start, at every step change and at the end, run
   `python3 ~/Developer/rf_prop/.claude/batch_status.py show` and show its output to Michael as a
   code block. Also keep Claude Code's task list with one item per task.

The steps, one `step` call each, in this order (subagents make these calls themselves):

- rp3-1: 1 worktree and reading; 2 the module; 3 link and scenario additions; 4 tests; 5 offline
  tests pass; 6 report; 7 commit, push and draft pull request.
- rp3-2: 1 worktree and reading; 2 the list; 3 tests against the loaders; 4 the `rf-prop params`
  command; 5 offline tests pass; 6 report; 7 commit, push and draft pull request.
- rp3-3: 1 worktree and reading; 2 the maps additions; 3 server and settings page; 4 load, save and
  check; 5 runs and the status bar; 6 tests; 7 look at it; 8 offline tests pass and report;
  9 commit, push and draft pull request.

## For each task

1. `step <task id> 1 worktree and reading`, and mark the task in progress in the task list.
2. Start a fresh subagent (the Agent tool, general-purpose) with this prompt, filled in:
   "You are task <task id> in `~/Developer/rf_prop`. Do the task in `<brief>`, reading
   `CLAUDE.md` first and following it, with these exceptions from the batch
   (`docs/tasks/rp3-batch.md`): make your worktree with `git worktree add
   ~/Developer/rf_prop_worktrees/<task id> -b <branch> <made from>`; open your draft pull request
   into `<base>` (`gh pr create --draft --base <base>`); before each of your steps run
   `python3 ~/Developer/rf_prop/.claude/batch_status.py step <task id> <n> <words>` with these
   steps: <the task's steps>. If you cannot finish (tests that will not pass, a change to the
   contract or to a file you do not own, a decision the brief leaves to the coordinator), stop,
   push what you have, and say so plainly. End with: your branch's last commit, whether the
   offline tests pass, and your report's 'For the coordinator' items."
3. When the subagent returns, check for yourself, in the task's worktree: the branch is pushed
   (`git ls-remote origin <branch>`), `python -m pytest -m "not network" -q` passes, the report
   exists, and the draft pull request is open. If all hold: `done <task id>`, mark it complete.
   If any fails or the subagent says it could not finish: `fail <task id> <what>`, and **stop the
   batch**: do not start the next task.

rp3-3's step 7 asks for screenshots of the page on Michael's Mac. If you cannot take them, say so
in the report and carry on; that alone does not stop the batch.

## Resuming a stopped batch

If Michael says to resume, do not run `init`: the state file keeps what is done. Start with the
first task that is not `done` in `batch_status.py show`, from its step 1 if it never started; a
task already marked `done` is not run again, and its branch (with any coordinator fix on it) is
the base for the next.

## At the end

Run `show` one last time and give Michael, in a few lines: each task's result and pull request,
anything any task put under "For the coordinator" or "For Michael", and, if the batch stopped,
where and why. Do not merge, and do not delete any worktree or branch.
