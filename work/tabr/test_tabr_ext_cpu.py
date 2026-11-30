"""CPU end-to-end test of the reopened ideas (tabr_ext + tabr_modal ext path) on a 40k-row fake volume:
each flag alone, all four combined, and a kill/resume that must be bit-identical."""
import json, os, shutil, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FAKE = os.path.join(os.environ.get("TMP", "/tmp"), "tabr_fakevol_ext")
os.environ["TABR_VOL_ROOT"] = FAKE; os.environ["TABR_XGB_ROUNDS"] = "20"
sys.path[:0] = [HERE, os.path.join(ROOT, "work", "transformer")]
n = 40_000
shutil.rmtree(FAKE, ignore_errors=True); os.makedirs(f"{FAKE}/cache")
S = os.path.join(ROOT, "out", "sid")
for f in ["tr_num", "tr_emb", "tr_tms", "y"]:
    np.save(f"{FAKE}/cache/{f}.npy", np.asarray(np.load(f"{S}/{f}.npy", mmap_mode="r")[:n]))
json.dump({"NUM": json.load(open(f"{S}/eda_artifacts.json"))["NUM_COLS"]}, open(f"{FAKE}/cache/meta.json", "w"))
import torch; torch.set_num_threads(8)
import tabr_modal as M
base = dict(ext=True, epochs=1, eval_eps=(0,), pred_chunk=1024, min_hist=3000)
arms = {"resid": dict(resid=True), "past": dict(past_gap=24.0, gap_emb=True), "cf": dict(cf=True),
        "keyf": dict(key_feats=200), "all4": dict(resid=True, past_gap=24.0, gap_emb=True, cf=True, key_feats=200)}
for name, c in arms.items():
    r = M._run_jobs([dict(fold="T", F=30_000, seeds=[0], cfg={**base, **c}, name=name)])
    assert r[0]["status"] == "ok", r; print(name, r[0]["auc"])
info = json.load(open(f"{FAKE}/tabr2/xgboff/30000/info.json")); print("xgb offset", info)
c2 = {**base, **arms["all4"], "epochs": 2, "eval_eps": (1,)}
r = M._run_jobs([dict(fold="T", F=30_000, seeds=[0], cfg=c2, name="full2")]); assert r[0]["status"] == "ok", r
os.environ["TABR_DIE_AFTER"] = "0"
r = M._run_jobs([dict(fold="T", F=30_000, seeds=[0], cfg=c2, name="kill2")]); assert r[0]["status"] == "error"
del os.environ["TABR_DIE_AFTER"]
r = M._run_jobs([dict(fold="T", F=30_000, seeds=[0], cfg=c2, name="kill2")]); assert r[0]["status"] == "ok", r
a = np.load(f"{FAKE}/tabr2/full2/T/s0_ep1_va.npy"); b = np.load(f"{FAKE}/tabr2/kill2/T/s0_ep1_va.npy")
print("resume max|diff|", float(np.abs(a - b).max())); assert np.array_equal(a, b)
print("OK")
