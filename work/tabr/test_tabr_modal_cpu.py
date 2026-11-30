"""CPU end-to-end test of tabr_modal.py on a 40k-row fake volume: prep, train, eval, kill + bit-identical resume."""
import json, os, shutil, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FAKE = os.path.join(os.environ.get("TMP", "/tmp"), "tabr_fakevol")
os.environ["TABR_VOL_ROOT"] = FAKE
sys.path[:0] = [HERE, os.path.join(ROOT, "work", "transformer")]
n = 40_000
shutil.rmtree(FAKE, ignore_errors=True); os.makedirs(f"{FAKE}/cache")
S = os.path.join(ROOT, "out", "sid")
for f in ["tr_num", "tr_emb", "tr_tms", "y"]:
    np.save(f"{FAKE}/cache/{f}.npy", np.asarray(np.load(f"{S}/{f}.npy", mmap_mode="r")[:n]))
for f in ["num", "emb", "tms"]:     # fake test part = train rows [40k, 50k)
    np.save(f"{FAKE}/cache/te_{f}.npy", np.asarray(np.load(f"{S}/tr_{f}.npy", mmap_mode="r")[n:n + 10_000]))
np.save(f"{FAKE}/cache/te_id.npy", np.arange(10_000))
json.dump({"NUM": json.load(open(f"{S}/eda_artifacts.json"))["NUM_COLS"]}, open(f"{FAKE}/cache/meta.json", "w"))
import torch; torch.set_num_threads(8)
import tabr_modal as M
cfg = dict(epochs=2, eval_eps=(0, 1), pred_chunk=1024)
r = M._run_jobs([dict(fold="T", F=30_000, seeds=[0], cfg=cfg, name="full")])
print(r); assert r[0]["status"] == "ok"
os.environ["TABR_DIE_AFTER"] = "0"
r2 = M._run_jobs([dict(fold="T", F=30_000, seeds=[0], cfg=cfg, name="kill")]); assert r2[0]["status"] == "error", r2
del os.environ["TABR_DIE_AFTER"]
r3 = M._run_jobs([dict(fold="T", F=30_000, seeds=[0], cfg=cfg, name="kill")]); assert r3[0]["status"] == "ok", r3
a = np.load(f"{FAKE}/tabr2/full/T/s0_ep1_va.npy"); b = np.load(f"{FAKE}/tabr2/kill/T/s0_ep1_va.npy")
print("resume max|diff|", float(np.abs(a - b).max()), "auc", r[0]["auc"], r3[0]["auc"])
assert np.array_equal(a, b), "resume is not bit-identical"
rf = M._run_jobs([dict(fold="FULL", seeds=[0], cfg=cfg)]); assert rf[0]["status"] == "ok", rf
pt = np.load(f"{FAKE}/tabr2/A3/FULL/s0_ep1_test.npy"); yt = np.load(f"{S}/y.npy", mmap_mode="r")[n:n + 10_000]
from sklearn.metrics import roc_auc_score
h = json.load(open(f"{FAKE}/tabr2/A3/FULL/s0_done.json"))["hist"]
print("FULL test preds", pt.shape, "auc on fake test", round(roc_auc_score(yt, pt), 4), "order_diff", [x["order_diff"] for x in h])
assert len(pt) == 10_000 and np.isfinite(pt).all()
print("OK")
