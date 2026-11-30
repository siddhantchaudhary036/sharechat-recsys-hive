"""tabr2 FULL fit -> out/merge/test/tabr2.csv (id,watched) + out/registry/tabr2/ with MANIFEST.md.

Downloads (bruno volume sid-sharechat) FULL test preds s{0,1}_ep5_test.npy, done.json, ep5 weights and te_id.npy; also
files the V2 fold preds/weights. Test pred = sigmoid(mean of the 2 seeds' logits). Verifies: 1,037,090 finite values in
[0,1], ids identical to sample_submission order, both seeds' order_diff < 1e-5.
"""
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "out/registry/tabr2"; FULL = REG / "full"; V2 = REG / "v2"
for d in (FULL, V2):
    d.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "MODAL_PROFILE": "modal-acct-b", "PYTHONIOENCODING": "utf-8"}


def get(remote, local_dir):
    subprocess.run(["modal", "volume", "get", "--force", "sid-sharechat", remote, str(local_dir)], env=env, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


for s in (0, 1):
    for f in (f"s{s}_ep5_test.npy", f"s{s}_done.json", f"s{s}_ep5_model.pt"):
        get(f"tabr2/A3/FULL/{f}", FULL)
    for f in (f"s{s}_ep5_va.npy", f"s{s}_done.json", f"s{s}_ep5_model.pt"):
        get(f"tabr2/A3/V2/{f}", V2)
get("tabr2/prep/1537638/te_id.npy", FULL)
for f in ("edges.npy", "miss_idx.npy", "meta.json"):
    get(f"tabr2/prep/1537638/{f}", FULL)

ids = np.load(FULL / "te_id.npy"); ss = pd.read_csv(ROOT / "data/sharechat/sample_submission.csv")
P = [np.load(FULL / f"s{s}_ep5_test.npy").astype(np.float64) for s in (0, 1)]
for s, p in enumerate(P):
    h = json.load(open(FULL / f"s{s}_done.json"))["hist"][-1]
    assert len(p) == len(ss) == 1_037_090 and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1, s
    assert h["order_diff"] is not None and h["order_diff"] < 1e-5, h
lg = np.mean([np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7))) for p in P], 0)
pt = 1 / (1 + np.exp(-lg))
assert (ids == ss["id"].to_numpy()).all(), "test id order differs from sample_submission"
sub = pd.DataFrame({"id": ids, "watched": pt})
out = ROOT / "out/merge/test/tabr2.csv"; sub.to_csv(out, index=False); shutil.copy(out, FULL / "tabr2.csv")
corr = float(np.corrcoef(P[0], P[1])[0, 1])


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]


from sklearn.metrics import roc_auc_score
y = np.load(ROOT / "out/sid/y.npy")[1_150_000:]
va = [np.load(V2 / f"s{s}_ep5_va.npy").astype(np.float64) for s in (0, 1)]
lv = np.mean([np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7))) for p in va], 0)
lines = ["# tabr2 registry (fixed TabR, tabr path, LOG 25 Nov 00:40 / 03:10)", "",
         "Recipe: Muse TabR arch + TabM PLE (32 bins, d 8) + self-exclusion + bank = all fit rows (50% sampled per "
         "training batch), AdamW 1e-3, cosine 6 epochs, BCE + 0.3 BPR, fixed epoch 5, seeds 0/1. Code work/tabr/tabr_modal.py.",
         "", f"V2 (fit [0,1.15M), valid [1.15M,N)): seed AUC {roc_auc_score(y, va[0]):.5f} / {roc_auc_score(y, va[1]):.5f}, "
         f"2-seed logit bag {roc_auc_score(y, lv):.5f}", "",
         f"FULL (all 1,537,638 train rows; bank = train rows only; float64 neighbour search): test seed corr {corr:.4f}; "
         f"order_diff s0/s1 {json.load(open(FULL/'s0_done.json'))['hist'][-1]['order_diff']:.2e} / "
         f"{json.load(open(FULL/'s1_done.json'))['hist'][-1]['order_diff']:.2e}", "", "| file | bytes | sha256[:12] |", "|---|---|---|"]
for d in (V2, FULL):
    for p in sorted(d.iterdir()):
        lines.append(f"| {p.relative_to(REG)} | {p.stat().st_size} | {sha(p)} |")
(REG / "MANIFEST.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines[:8])); print("wrote", out, "sha", sha(out), "mean pred", float(pt.mean()))
