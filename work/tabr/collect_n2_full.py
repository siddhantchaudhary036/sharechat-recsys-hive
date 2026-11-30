"""Wait for an N2 FULL fit on krishna (arm = argv[1], default fw54), download + verify, place at
out/merge/test/n2_<arm>.csv + out/registry/n2_<arm>/."""
import hashlib, json, os, shutil, sys, time
from pathlib import Path
import numpy as np, pandas as pd
os.environ.setdefault("MODAL_PROFILE", "modal-acct-k")
import modal
ROOT = Path(__file__).resolve().parents[2]; vol = modal.Volume.from_name("sid-sharechat"); rd = "tabr2/n2/FULL"
ARM = sys.argv[1] if len(sys.argv) > 1 else "fw54"
out = ROOT / f"out/registry/n2_{ARM}"; out.mkdir(parents=True, exist_ok=True)
sha = lambda q: hashlib.sha256(open(q, "rb").read()).hexdigest()[:12]
t_end = time.time() + 3600
while time.time() < t_end:
    try: names = {e.path.split("/")[-1] for e in vol.listdir(rd)}
    except Exception: names = set()
    if f"{ARM}_full.json" in names: break
    time.sleep(30)
for f in (f"{ARM}_full.json", f"{ARM}.csv", f"{ARM}_s0.ubj", f"{ARM}_s1.ubj", f"{ARM}_s0_test.npy", f"{ARM}_s1_test.npy"):
    with open(out / f, "wb") as fh:
        for ch in vol.read_file(f"{rd}/{f}"): fh.write(ch)
r = json.load(open(out / f"{ARM}_full.json")); s = pd.read_csv(out / f"{ARM}.csv"); ss = pd.read_csv(ROOT / "data/sharechat/sample_submission.csv")
w = s["watched"].to_numpy()
ok = len(s) == len(ss) == 1_037_090 and (s["id"].to_numpy() == ss["id"].to_numpy()).all() and np.isfinite(w).all() and w.min() >= 0 and w.max() <= 1
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
x = pd.read_csv(ROOT / "out/merge/test/xgb.csv")["watched"].to_numpy(); c = float(np.corrcoef(lg(w), lg(x))[0, 1])
dst = ROOT / f"out/merge/test/n2_{ARM}.csv"; shutil.copy(out / f"{ARM}.csv", dst)
lines = [f"# N2 {ARM} FULL fit (sid 1771ead8 recipe; see work/tabr/n2_modal.py ARMS)", "", json.dumps(r), f"verified={ok}",
         f"test logit corr vs xgb.csv {c:.4f}", "", "| file | bytes | sha256[:12] |", "|---|---|---|"]
lines += [f"| {q.name} | {q.stat().st_size} | {sha(q)} |" for q in sorted(out.iterdir()) if q.suffix != ".md"]
(out / "MANIFEST.md").write_text("\n".join(lines) + "\n")
print(time.strftime("%H:%M:%S"), f"N2 {ARM} READY verified={ok} mean={w.mean():.5f} seed_corr={r['seed_corr']:.4f} corr_xgb={c:.4f} csv_sha={sha(dst)} -> {dst}", flush=True)
