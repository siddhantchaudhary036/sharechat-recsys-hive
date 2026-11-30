"""Launch ONE Modal GPU task for nn-pipeline: a short job list run in order inside one container (`run_jobs`).
Siddhant 2026-11-24: one Modal task at a time, nothing queued in Modal; look at the logs, analyse, dream pass,
and only then launch the next task.

  python launch.py <wave> <config>[,<config>...] [folds]      e.g.  python launch.py W5 c4,c4_hct V2

Env: MODAL_PROFILE (default modal-acct-k), NN_APP (default nn-pipeline-nn), NN_VOL (default tf-sharechat),
     NN_OUTREL (results dir on the volume, default nnp), FORCE=1 (rerun finished jobs), FINAL="name:config:epochs:nseeds".
Deploy first, after every edit of nn_modal.py (same env):
  NN_APP=nn-pipeline-nn NN_VOL=tf-sharechat NN_OUT=/vol/nnp NN_XCACHE=/vol/nn/cache modal deploy nn_modal.py
"""
import os, sys, json, subprocess
os.environ.setdefault("MODAL_PROFILE", "modal-acct-k")
APP = os.environ.setdefault("NN_APP", "nn-pipeline-nn")
VOL = os.environ.setdefault("NN_VOL", "tf-sharechat")
REL = os.environ.get("NN_OUTREL", "nnp")
import modal
from configs import CONFIGS

wave, names = sys.argv[1], ([] if sys.argv[2] == "-" else sys.argv[2].split(","))   # "-" = final_fit only (FINAL env)
folds = (sys.argv[3] if len(sys.argv) > 3 else "K1,V1,K3,V2").split(",")
force = os.environ.get("FORCE") == "1"

# one task at a time: refuse while this app already has a running container
apps = json.loads(subprocess.run([sys.executable, "-m", "modal", "app", "list", "--json"], capture_output=True, text=True,
                                 encoding="utf-8", errors="replace").stdout or "[]")
busy = [a for a in apps if a.get("Description") == APP and int(a.get("Tasks", 0) or 0) > 0]
if busy and not force:
    raise SystemExit(f"REFUSED: {APP} already has a running task ({busy[0].get('App ID')}); one Modal task at a time")

vol = modal.Volume.from_name(VOL)
try:
    have = {e.path.rsplit("/", 1)[-1] for e in vol.listdir(f"{REL}/results/{wave}")}
except Exception:
    have = set()
jobs = []
for n in names:
    assert n in CONFIGS, f"unknown config {n}"
for f in folds:                                      # fold-outer: configs on the same fold share one prepared fold
    for n in names:
        jn = f"{n}__{f}.json"
        if jn in have and not force:                 # idempotent relaunch (GPU checkpoint protocol): skip finished jobs
            r = json.loads(b"".join(vol.read_file(f"{REL}/results/{wave}/{jn}")))
            if r.get("status") == "ok":
                print(f"skip {wave}/{n}__{f} (done)"); continue
        jobs.append({"fn": "train_fold", "cfg": {**CONFIGS[n], "name": n, "wave": wave, "fold": f, "force": force}})
for extra in os.environ.get("FINAL", "").split(";"):
    if extra:                                        # FINAL="name:config:epochs:nseeds"
        nm, cf, ep, ns = extra.split(":")
        jobs.append({"fn": "final_fit", "cfg": {**CONFIGS[cf], "name": nm, "final_epochs": float(ep) if "." in ep else int(ep),
                                                "seeds": list(range(int(ns)))}})
if jobs:
    c = modal.Function.from_name(APP, "run_jobs").spawn(jobs)
    print(f"launched ONE task with {len(jobs)} job(s) in order: {[j['cfg']['name'] + '__' + j['cfg'].get('fold', 'FULL') for j in jobs]}")
    print(f"call={c.object_id}   logs: modal app logs {APP}")
