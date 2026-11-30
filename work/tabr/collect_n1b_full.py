"""Wait for the N1b A / B FULL fits on krishna, then download + verify each test csv as soon as it lands.
Writes out/registry/n1b/{A,B}/ (csv, json, boosters, per-seed preds, MANIFEST) and out/merge/test/n1b_{A,B}.csv.
Checks: 1,037,090 rows, ids == sample_submission order, finite, in [0,1], batch-independence diff < 1e-4 (from json).
Usage: python work/tabr/collect_n1b_full.py   (polls every 60 s, up to 2.5 h)"""
import hashlib, json, os, shutil, time
from pathlib import Path
import numpy as np, pandas as pd

os.environ.setdefault("MODAL_PROFILE", "modal-acct-k")
import modal
ROOT = Path(__file__).resolve().parents[2]
vol = modal.Volume.from_name("sid-sharechat")
ss = pd.read_csv(ROOT / "data/sharechat/sample_submission.csv")
todo = {"A": "tabr2/n1b/FULL_A_std", "B": "tabr2/n1b/FULL_B_std"}


def p(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


def get(rp, lp):
    with open(str(lp) + ".part", "wb") as f:
        for ch in vol.read_file(rp): f.write(ch)
    os.replace(str(lp) + ".part", lp)


sha = lambda q: hashlib.sha256(open(q, "rb").read()).hexdigest()[:12]
t_end = time.time() + 2.5 * 3600
while todo and time.time() < t_end:
    for arm, rd in list(todo.items()):
        try:
            names = {e.path.split("/")[-1] for e in vol.listdir(rd)}
        except Exception:
            names = set()
        if "n1b_full.json" not in names:
            continue
        out = ROOT / f"out/registry/n1b/{arm}"; out.mkdir(parents=True, exist_ok=True)
        for f in ("n1b_full.json", "n1b.csv", "n1b_s0.ubj", "n1b_s1.ubj", "n1b_s0_test.npy", "n1b_s1_test.npy"):
            if f in names: get(f"{rd}/{f}", out / f)
        r = json.load(open(out / "n1b_full.json")); s = pd.read_csv(out / "n1b.csv"); w = s["watched"].to_numpy()
        ok = (len(s) == len(ss) == 1_037_090 and (s["id"].to_numpy() == ss["id"].to_numpy()).all() and np.isfinite(w).all()
              and w.min() >= 0 and w.max() <= 1 and all(v < 1e-4 for v in r["batch_indep"].values()))
        dst = ROOT / f"out/merge/test/n1b_{arm}.csv"; shutil.copy(out / "n1b.csv", dst)
        lines = [f"# N1b arm {arm} FULL fit ({r['rule']} rule)", "", json.dumps({k: r[k] for k in r if k != 'batch_indep'}),
                 f"batch_indep {r['batch_indep']}", f"verified={ok}", "", "| file | bytes | sha256[:12] |", "|---|---|---|"]
        lines += [f"| {q.name} | {q.stat().st_size} | {sha(q)} |" for q in sorted(out.iterdir()) if q.suffix != ".md"]
        (out / "MANIFEST.md").write_text("\n".join(lines) + "\n")
        p(f"ARM {arm} READY verified={ok} mean={w.mean():.5f} rows={len(s)} seed_corr={r.get('seed_corr')} "
          f"minutes={r.get('minutes'):.1f} csv_sha={sha(dst)} -> {dst}")
        del todo[arm]
    if todo:
        time.sleep(60)
p("DONE" if not todo else f"TIMEOUT waiting for {list(todo)}")
