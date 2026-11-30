"""CPU end-to-end test of legs2_modal._run_jobs on a tiny fake volume (synthetic data in the real prep layout).
Checks: both legs train on a fold and on FULL; preds, weights and test files land; done seeds are skipped; a seed killed
after epoch 0 resumes from its checkpoint and matches an uninterrupted run; TabR test preds are row-order independent
(asserted inside the job). Run from work/merge: python test_legs2_cpu.py"""
import os, sys, json, tempfile, shutil, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
root = tempfile.mkdtemp(); os.environ["LEGS_VOL_ROOT"] = root
sys.path[:0] = [HERE, os.path.join(HERE, "..", "retrieval")]
N, NT, d, F1 = 3000, 800, 12, 2000
src = open(os.path.join(HERE, "legs2_modal.py")).read()
src = src.replace("N = 1_537_638", f"N = {N}").replace("F == 1_537_638", f"F == {N}").replace('"K1": 600_000', f'"K1": {F1}')
L = types.ModuleType("legs2_toy"); L.__file__ = os.path.join(HERE, "legs2_modal.py")
exec(compile(src, L.__file__, "exec"), L.__dict__)
class _V:
    def commit(self): pass
L.vol = _V()
rng = np.random.default_rng(0)
Xtr = rng.normal(size=(N, d)).astype(np.float32); Xtr[rng.random((N, d)) < 0.05] = np.nan
Xte = rng.normal(size=(NT, d)).astype(np.float32)
y = (np.nan_to_num(Xtr[:, 0]) + 0.5 * np.nan_to_num(Xtr[:, 1]) + rng.normal(size=N) > 1.5).astype(np.float32)
def prep(F, part, X):
    dd = f"{root}/tf/prep/{part}_{F}_{L.PREP_HASH}"; os.makedirs(dd, exist_ok=True)
    np.save(f"{dd}/X.npy", X)
    ed = np.maximum.accumulate(np.nanquantile(Xtr[:F], np.linspace(0, 1, 33), axis=0).T.astype(np.float32), axis=1)
    np.save(f"{dd}/edges.npy", ed); np.save(f"{dd}/miss_idx.npy", np.arange(d))
    json.dump({"names": [f"c{i}" for i in range(d)]}, open(f"{dd}/meta.json", "w"))
os.makedirs(f"{root}/cache"); np.save(f"{root}/cache/y.npy", y)
prep(F1, "tr", Xtr); prep(N, "tr", Xtr); prep(N, "te", Xte)
import legs2_core as C
C.DCN_CFG.update(epochs=2, batch=64); C.TABR_CFG.update(epochs=2, batch=128, k=10)
out = L._run_jobs([{"leg": "dcn", "fold": "K1", "seeds": [0, 1]}, {"leg": "tabr", "fold": "K1", "seeds": [0]},
                   {"leg": "dcn", "fold": "FULL", "seeds": [0]}, {"leg": "tabr", "fold": "FULL", "seeds": [0]}])
for o in out: print(o)
assert all(o["status"] == "ok" for o in out), out
for leg in ("dcn", "tabr"):
    a = np.load(f"{root}/merge2/{leg}/K1/s0_ep1_va.npy"); assert a.shape == (N - F1,) and np.isfinite(a).all()
    t = np.load(f"{root}/merge2/{leg}/FULL/s0_ep1_test.npy"); assert t.shape == (NT,) and np.isfinite(t).all()
    assert os.path.exists(f"{root}/merge2/{leg}/K1/s0_ep1_model.pt") and os.path.exists(f"{root}/merge2/{leg}/FULL/s0_ep1_model.pt")
assert L._run_jobs([{"leg": "dcn", "fold": "K1", "seeds": [0, 1]}])[0]["status"] == "ok"      # skip path
orig = C.run_seed
class Stop(Exception): pass
for leg in ("dcn", "tabr"):
    ref = np.load(f"{root}/merge2/{leg}/K1/s0_ep1_va.npy"); shutil.rmtree(f"{root}/merge2/{leg}/K1")
    def stop_after0(*a, **k):
        save = a[10]
        def sv(st):
            save(st)
            if st["epoch"] == 0: raise Stop()
        return orig(*a[:10], sv, a[11], **k)
    C.run_seed = stop_after0
    assert L._run_jobs([{"leg": leg, "fold": "K1", "seeds": [0]}])[0]["status"] == "error"
    assert os.path.exists(f"{root}/merge2/{leg}/K1/s0_ckpt.pt")
    C.run_seed = orig
    assert L._run_jobs([{"leg": leg, "fold": "K1", "seeds": [0]}])[0]["status"] == "ok"
    diff = np.abs(np.load(f"{root}/merge2/{leg}/K1/s0_ep1_va.npy") - ref).max()
    print(leg, "resume vs uninterrupted max diff", diff); assert diff < 1e-5
shutil.rmtree(root); print("ALL OK")
