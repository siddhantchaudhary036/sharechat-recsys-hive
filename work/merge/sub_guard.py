"""Deadline guard for Kaggle submissions (Siddhant 2026-11-25 ~02:40 IST: "do not waste the 3 submissions", he is asleep
and pre-authorised 3 submissions before the daily reset at 00:00 UTC = 05:30 IST).

  python work/merge/sub_guard.py status            used/left today (UTC day) + queue
  python work/merge/sub_guard.py submit <n>        submit queue item n now (if a slot is left)
  python work/merge/sub_guard.py guard <HH:MM UTC> wait until that UTC time, then fill every slot left today from the queue

Queue: out/merge/queue/<n>_<label>.csv with <n>_<label>.txt = the submission message. Items are used in order of n;
an item whose file name already appears in today's Kaggle submissions is skipped. Kaggle's own submission list is the
only source of truth for "used today", so a manual submit and the guard can never double-spend a slot.
"""
import datetime as dt, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; Q = ROOT / "out/merge/queue"; Q.mkdir(parents=True, exist_ok=True)
LOGF = Q / "guard.log"; LIMIT = 5; COMP = "sharechat"


def log(*a):
    s = f"{dt.datetime.now().strftime('%H:%M:%S')} " + " ".join(str(x) for x in a); print(s, flush=True)
    with open(LOGF, "a", encoding="utf-8") as f: f.write(s + "\n")


def today_subs():
    r = subprocess.run(["kaggle", "competitions", "submissions", COMP, "--csv"], capture_output=True, text=True, encoding="utf-8")
    rows = [l.split(",") for l in r.stdout.strip().splitlines()[1:] if l.strip()]
    day = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    return [x for x in rows if len(x) > 2 and x[2].startswith(day)]          # columns: ref,fileName,date,...


def queue():
    return sorted([p for p in Q.glob("*.csv")], key=lambda p: int(p.name.split("_")[0]))


def submit(p):
    msg = (p.with_suffix(".txt").read_text(encoding="utf-8").strip() if p.with_suffix(".txt").exists() else p.stem)[:250]
    log("SUBMIT", p.name, "|", msg)
    r = subprocess.run(["kaggle", "competitions", "submit", "-c", COMP, "-f", str(p), "-m", msg], capture_output=True, text=True, encoding="utf-8")
    log("  ->", (r.stdout + r.stderr).strip()[-300:])
    return r.returncode == 0


def fill():
    used = today_subs(); names = {x[1] for x in used}; left = LIMIT - len(used)
    log(f"used today {len(used)}, left {left}")
    for p in queue():
        if left <= 0: break
        if p.name in names: continue
        if submit(p): left -= 1; time.sleep(20)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "status":
        u = today_subs(); print(f"used today (UTC) {len(u)}/{LIMIT}:", [x[1] for x in u]); print("queue:", [p.name for p in queue()])
    elif cmd == "submit":
        n = sys.argv[2]; used = today_subs()
        if len(used) >= LIMIT: log("no slot left"); sys.exit(1)
        p = [q for q in queue() if q.name.split("_")[0] == n][0]; submit(p)
    elif cmd == "guard":
        hh, mm = map(int, sys.argv[2].split(":")); now = dt.datetime.now(dt.timezone.utc)
        t = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        log(f"guard armed: fires at {t:%H:%M} UTC ({(t - now).total_seconds() / 60:.0f} min)")
        while dt.datetime.now(dt.timezone.utc) < t: time.sleep(30)
        fill(); log("guard done")
