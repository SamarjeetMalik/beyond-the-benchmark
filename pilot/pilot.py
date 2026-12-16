#!/usr/bin/env python3
"""Effort logger for the single-researcher pilot of "Beyond the Benchmark".

Standard library only. All state lives in pilot/data/ (tasks.json, events.jsonl, active.json).
Events are append-only; nothing is ever rewritten except the task registry's outcome fields.

Typical day:
    ./pilot.py start T07 debugging      # timer runs
    ./pilot.py stop --note "fixed seed"
    ./pilot.py gate T07 fail --by "Reviewer A" --note "CI misses edge case"
    ./pilot.py start T07 correction     # after a failed gate, time counts as fallback
    ./pilot.py fallback-done T07 pass
See PROTOCOL.md for the rules these commands enforce.
"""
import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
TASKS = DATA / "tasks.json"
EVENTS = DATA / "events.jsonl"
ACTIVE = DATA / "active.json"

ACTIVITIES = ["setup", "specification", "steering", "monitoring", "debugging",
              "verification", "correction", "integration"]
STRATA = ["literature", "analysis", "implementation", "writing"]
BUDGET_MULTIPLIER = 2.0      # attempt budget = 2 x ex-ante human-hours estimate (preregistered)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def die(msg):
    sys.exit(f"error: {msg}")


def load_tasks():
    if not TASKS.exists():
        return {"randomization": None, "tasks": {}}
    return json.loads(TASKS.read_text())


def save_tasks(db):
    DATA.mkdir(exist_ok=True)
    tmp = TASKS.with_suffix(".tmp")
    tmp.write_text(json.dumps(db, indent=2))
    tmp.replace(TASKS)


def append_event(ev):
    DATA.mkdir(exist_ok=True)
    with EVENTS.open("a") as f:
        f.write(json.dumps(ev) + "\n")


def events():
    if not EVENTS.exists():
        return []
    return [json.loads(line) for line in EVENTS.read_text().splitlines() if line.strip()]


def task_or_die(db, tid):
    if tid not in db["tasks"]:
        die(f"unknown task {tid}")
    return db["tasks"][tid]


def phase_of(task):
    """attempt until the gate fails; fallback afterwards; closed once accepted."""
    if task["accepted"] is True or task["fallback_outcome"] == "pass":
        return "closed"
    return "fallback" if task["accepted"] is False else "attempt"


def minutes_by_phase(tid):
    out = {"attempt": 0.0, "fallback": 0.0}
    for ev in events():
        if ev["type"] == "work" and ev["task"] == tid:
            out[ev["phase"]] += ev["minutes"]
    return out


# ------------------------------------------------------------------ commands
def cmd_add_task(a):
    db = load_tasks()
    if db["randomization"]:
        die("tasks are frozen after randomization; add new tasks to a later wave")
    if a.id in db["tasks"]:
        die(f"{a.id} already exists")
    if a.stratum not in STRATA:
        die(f"stratum must be one of {STRATA}")
    db["tasks"][a.id] = {
        "id": a.id, "stratum": a.stratum, "estimate_h": a.estimate_h, "description": a.desc,
        "gate": a.gate, "added": now(), "block": None, "condition": None,
        "accepted": None, "gate_by": None, "fallback_outcome": None,
        "model_version": None,
    }
    save_tasks(db)
    print(f"added {a.id} ({a.stratum}, est {a.estimate_h} h)")


def cmd_randomize(a):
    db = load_tasks()
    if db["randomization"]:
        die("already randomized on " + db["randomization"]["at"] + "; re-randomizing would void the pilot")
    rng = random.Random(a.seed)
    blocks, bid = [], 0
    for stratum in STRATA:
        ts = sorted((t for t in db["tasks"].values() if t["stratum"] == stratum),
                    key=lambda t: t["estimate_h"])
        for i in range(0, len(ts) - 1, 2):              # adjacent-estimate pairs within stratum
            pair = [ts[i], ts[i + 1]]
            rng.shuffle(pair)
            pair[0]["condition"], pair[1]["condition"] = "ai", "human"
            for t in pair:
                t["block"] = f"B{bid:02d}"
            blocks.append([t["id"] for t in pair])
            bid += 1
        if len(ts) % 2:                                 # odd one out: coin flip, own block
            t = ts[-1]
            t["condition"] = rng.choice(["ai", "human"])
            t["block"] = f"B{bid:02d}"
            blocks.append([t["id"]])
            bid += 1
    db["randomization"] = {"seed": a.seed, "at": now(), "blocks": blocks}
    save_tasks(db)
    for b in blocks:
        print("  " + "  vs  ".join(f"{tid}:{db['tasks'][tid]['condition']}" for tid in b))
    print(f"randomized {len(db['tasks'])} tasks into {len(blocks)} blocks (seed {a.seed})")


def cmd_start(a):
    db = load_tasks()
    t = task_or_die(db, a.id)
    if not db["randomization"]:
        die("randomize before starting work")
    if a.activity not in ACTIVITIES:
        die(f"activity must be one of {ACTIVITIES}")
    if phase_of(t) == "closed":
        die(f"{a.id} is already accepted")
    if ACTIVE.exists():
        die("a timer is already running: " + ACTIVE.read_text())
    if t["condition"] == "ai" and a.model:
        t["model_version"] = a.model
        save_tasks(db)
    ACTIVE.write_text(json.dumps({"task": a.id, "activity": a.activity, "role": a.role,
                                  "phase": phase_of(t), "start": now()}))
    print(f"started {a.id} [{t['condition']}, {phase_of(t)}] {a.activity}")


def cmd_stop(a):
    if not ACTIVE.exists():
        die("no timer running")
    act = json.loads(ACTIVE.read_text())
    start = datetime.fromisoformat(act["start"])
    minutes = (datetime.now(timezone.utc) - start).total_seconds() / 60
    append_event({"type": "work", "task": act["task"], "activity": act["activity"],
                  "role": act["role"], "phase": act["phase"], "start": act["start"],
                  "end": now(), "minutes": round(minutes, 2), "retro": False, "note": a.note})
    ACTIVE.unlink()
    print(f"logged {minutes:.1f} min on {act['task']} ({act['activity']}, {act['phase']})")
    _budget_warning(act["task"])


def cmd_log(a):
    """Retrospective entry, flagged retro=True and reported separately in the analysis."""
    db = load_tasks()
    t = task_or_die(db, a.id)
    if a.activity not in ACTIVITIES:
        die(f"activity must be one of {ACTIVITIES}")
    append_event({"type": "work", "task": a.id, "activity": a.activity, "role": a.role,
                  "phase": phase_of(t), "start": None, "end": now(), "minutes": a.minutes,
                  "retro": True, "note": a.note})
    print(f"logged {a.minutes} retro min on {a.id}")
    _budget_warning(a.id)


def _budget_warning(tid):
    t = load_tasks()["tasks"][tid]
    used = minutes_by_phase(tid)["attempt"] / 60
    budget = BUDGET_MULTIPLIER * t["estimate_h"]
    if phase_of(t) == "attempt" and used > budget:
        print(f"  BUDGET EXCEEDED: {used:.1f} h > {budget:.1f} h. Preregistered rule: record "
              f"`gate {tid} fail --note budget` now and continue as fallback.")


def cmd_gate(a):
    db = load_tasks()
    t = task_or_die(db, a.id)
    if ACTIVE.exists() and json.loads(ACTIVE.read_text())["task"] == a.id:
        die("stop the running timer first")
    if t["accepted"] is not None:
        die(f"gate for {a.id} already recorded ({t['accepted']})")
    t["accepted"] = a.outcome == "pass"
    t["gate_by"] = a.by
    save_tasks(db)
    append_event({"type": "gate", "task": a.id, "outcome": a.outcome, "by": a.by,
                  "at": now(), "note": a.note})
    print(f"{a.id}: attempt {'ACCEPTED' if t['accepted'] else 'FAILED -> fallback phase'}")


def cmd_fallback_done(a):
    db = load_tasks()
    t = task_or_die(db, a.id)
    if t["accepted"] is not False:
        die(f"{a.id} has no failed attempt")
    t["fallback_outcome"] = a.outcome
    save_tasks(db)
    append_event({"type": "fallback_gate", "task": a.id, "outcome": a.outcome, "by": a.by,
                  "at": now(), "note": a.note})
    print(f"{a.id}: fallback {a.outcome}")


def cmd_status(a):
    db = load_tasks()
    if ACTIVE.exists():
        print("RUNNING:", ACTIVE.read_text())
    print(f"{'task':6} {'cond':6} {'block':5} {'est h':>5} {'att h':>6} {'fb h':>5}  phase")
    for t in sorted(db["tasks"].values(), key=lambda t: (t["block"] or "", t["id"])):
        m = minutes_by_phase(t["id"])
        print(f"{t['id']:6} {str(t['condition']):6} {str(t['block']):5} {t['estimate_h']:5.1f} "
              f"{m['attempt']/60:6.2f} {m['fallback']/60:5.2f}  {phase_of(t)}")


def cmd_export(a):
    """Write one record per task in the paper's schema (Appendix C)."""
    db = load_tasks()
    recs = []
    for t in db["tasks"].values():
        by_act, by_role = {k: 0.0 for k in ACTIVITIES}, {}
        fb_by_role, retro = {}, 0.0
        for ev in events():
            if ev["type"] != "work" or ev["task"] != t["id"]:
                continue
            retro += ev["minutes"] if ev["retro"] else 0
            if ev["phase"] == "attempt":
                by_act[ev["activity"]] += ev["minutes"]
                by_role[ev["role"]] = by_role.get(ev["role"], 0) + ev["minutes"]
            else:
                fb_by_role[ev["role"]] = fb_by_role.get(ev["role"], 0) + ev["minutes"]
        recs.append({
            "task_id": t["id"], "task_family": t["stratum"], "block": t["block"],
            "estimate_h": t["estimate_h"], "condition": t["condition"],
            "model_version": t["model_version"], "accepted": t["accepted"],
            "human_minutes_by_activity": by_act, "human_minutes_by_role": by_role,
            "fallback_process": "human-only", "fallback_executor": "same participant",
            "fallback_start_state": "failed_artifacts", "fallback_minutes_by_role": fb_by_role,
            "fallback_outcome": t["fallback_outcome"], "fallback_measured": True,
            "retro_minutes": retro, "gate_by": t["gate_by"],
        })
    out = DATA / "records.json"
    out.write_text(json.dumps(recs, indent=2))
    print(f"wrote {len(recs)} records to {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("add-task"); s.add_argument("id"); s.add_argument("--stratum", required=True)
    s.add_argument("--estimate-h", type=float, required=True,
                   help="your honest estimate of hours to do it WITHOUT AI, made now")
    s.add_argument("--desc", required=True); s.add_argument("--gate", required=True,
                   help="the acceptance criterion, written before randomization")
    s.set_defaults(f=cmd_add_task)
    s = sub.add_parser("randomize"); s.add_argument("--seed", type=int, required=True); s.set_defaults(f=cmd_randomize)
    s = sub.add_parser("start"); s.add_argument("id"); s.add_argument("activity")
    s.add_argument("--role", default="self"); s.add_argument("--model", help="AI model id (AI arm)")
    s.set_defaults(f=cmd_start)
    s = sub.add_parser("stop"); s.add_argument("--note", default=""); s.set_defaults(f=cmd_stop)
    s = sub.add_parser("log"); s.add_argument("id"); s.add_argument("activity"); s.add_argument("minutes", type=float)
    s.add_argument("--role", default="self"); s.add_argument("--note", default=""); s.set_defaults(f=cmd_log)
    s = sub.add_parser("gate"); s.add_argument("id"); s.add_argument("outcome", choices=["pass", "fail"])
    s.add_argument("--by", required=True); s.add_argument("--note", default=""); s.set_defaults(f=cmd_gate)
    s = sub.add_parser("fallback-done"); s.add_argument("id"); s.add_argument("outcome", choices=["pass", "fail"])
    s.add_argument("--by", required=True); s.add_argument("--note", default=""); s.set_defaults(f=cmd_fallback_done)
    sub.add_parser("status").set_defaults(f=cmd_status)
    sub.add_parser("export").set_defaults(f=cmd_export)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
