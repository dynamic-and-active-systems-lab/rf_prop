#!/usr/bin/env python3
"""Status of a batch of tasks, for Michael to watch: one bar for the batch, one per task.

The state lives in one file in the main checkout, .claude/batch-status.json (not tracked), so a
task working in its own worktree updates the same file the status line reads.

  batch_status.py init <batch> <id>:<steps>:<title> ...   start a batch (overwrites the file)
  batch_status.py step <id> <n> <words>                   task <id> is on step n (1-based)
  batch_status.py done <id>                               task <id> finished
  batch_status.py fail <id> <words>                       task <id> stopped; the batch stops
  batch_status.py show                                    print every bar (for the chat)
  batch_status.py line                                    one line for Claude Code's status line
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

WIDTH = 20


def _status_file() -> Path:
    here = Path(__file__).resolve().parent
    try:
        common = subprocess.run(["git", "-C", str(here), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, timeout=5).stdout.strip()
        if common:
            return Path(common).parent / ".claude" / "batch-status.json"
    except Exception:
        pass
    return here / "batch-status.json"


def _load() -> dict | None:
    f = _status_file()
    return json.loads(f.read_text()) if f.exists() else None


def _save(s: dict) -> None:
    f = _status_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=1))
    tmp.replace(f)


def _bar(frac: float, width: int = WIDTH) -> str:
    n = max(0, min(width, round(frac * width)))
    return "█" * n + "░" * (width - n)


def _clock(seconds: float) -> str:
    seconds = int(max(0, seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _task(s: dict, tid: str) -> dict:
    for t in s["tasks"]:
        if t["id"] == tid:
            return t
    raise SystemExit(f"no task {tid!r} in the batch")


def _fractions(s: dict) -> tuple[float, list[float]]:
    per = []
    for t in s["tasks"]:
        if t["state"] == "done":
            per.append(1.0)
        elif t["state"] in ("running", "failed"):
            per.append((t["step"] - 1) / t["steps"])
        else:
            per.append(0.0)
    return sum(per) / len(per), per


def show(s: dict) -> str:
    now = time.time()
    total, per = _fractions(s)
    done = sum(t["state"] == "done" for t in s["tasks"])
    elapsed = now - s["started"]
    left = f", about {_clock(elapsed / total * (1 - total))} left" if 0.05 < total < 1 else ""
    state = "stopped" if any(t["state"] == "failed" for t in s["tasks"]) else ("done" if done == len(s["tasks"]) else "running")
    lines = [f"{s['batch']:<8} [{_bar(total)}]  {done} of {len(s['tasks'])} tasks, {state}; elapsed {_clock(elapsed)}{left}"]
    for t, f in zip(s["tasks"], per):
        if t["state"] == "done":
            what = f"done in {_clock(t['finished'] - t['started'])}"
        elif t["state"] == "running":
            what = f"step {t['step']} of {t['steps']}: {t['step_name']} ({_clock(now - t['started'])})"
        elif t["state"] == "failed":
            what = f"STOPPED at step {t['step']} of {t['steps']}: {t['step_name']}"
        else:
            what = "waiting"
        lines.append(f"{t['id']:<8} [{_bar(f)}]  {what}")
    return "\n".join(lines)


def line(s: dict | None) -> str:
    if s is None:
        try:
            info = json.loads(sys.stdin.read() or "{}")
        except Exception:
            info = {}
        model = (info.get("model") or {}).get("display_name", "")
        return f"rf_prop{(' · ' + model) if model else ''}"
    total, per = _fractions(s)
    done = sum(t["state"] == "done" for t in s["tasks"])
    out = f"{s['batch']} {_bar(total, 10)} {done}/{len(s['tasks'])}"
    cur = next((t for t in s["tasks"] if t["state"] in ("running", "failed")), None)
    if cur:
        f = (cur["step"] - 1) / cur["steps"]
        flag = "STOPPED " if cur["state"] == "failed" else ""
        out += f" │ {flag}{cur['id']} {_bar(f, 10)} {cur['step']}/{cur['steps']} {cur['step_name']}"
    return out


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd, args = argv[0], argv[1:]
    if cmd == "init":
        tasks = []
        for spec in args[1:]:
            tid, steps, title = spec.split(":", 2)
            tasks.append({"id": tid, "title": title, "steps": int(steps), "step": 0, "step_name": "",
                          "state": "pending", "started": None, "finished": None})
        _save({"batch": args[0], "started": time.time(), "tasks": tasks})
    elif cmd in ("step", "done", "fail"):
        s = _load()
        if s is None:
            raise SystemExit("no batch running: use init first")
        t = _task(s, args[0])
        if cmd == "step":
            if t["state"] == "pending":
                t["started"] = time.time()
            t.update(state="running", step=int(args[1]), step_name=" ".join(args[2:]))
        elif cmd == "done":
            t.update(state="done", step=t["steps"], step_name="done", finished=time.time())
        else:
            t.update(state="failed", step_name=" ".join(args[1:]) or t["step_name"])
        _save(s)
        print(show(s))
    elif cmd == "show":
        s = _load()
        print(show(s) if s else "no batch running")
    elif cmd == "line":
        print(line(_load()))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
