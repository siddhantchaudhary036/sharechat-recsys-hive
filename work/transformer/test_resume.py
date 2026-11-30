"""CPU test of the checkpoint protocol: a run killed after its k-th epoch checkpoint and resumed must reproduce the
uninterrupted run exactly (same per-epoch losses/AUCs, same best preds). Uses the smoke_cpu.py mini-cache.
Usage (from work/transformer/):  python test_resume.py <scratch_dir>
"""
import sys, io, copy
import numpy as np, torch
sys.path.insert(0, ".")
import tf_data
from tf_train import DEFAULT, run_seed, to_device

SCR = sys.argv[1]
tf_data.V = SCR; tf_data.OUT = f"{SCR}/nn"
F = 42_000; tf_data.SCHEMES["SMK"] = F
cfg = {**DEFAULT, **dict(d=16, layers=1, heads=2, ff=32, head_hidden=16, proj_dim=8, batch=512, warmup=5, warmup_ft=3,
                         epochs_joint=3, epochs_ft=2, patience_joint=9, patience_ft=9, attn_dropout=False)}
D = tf_data._prepare(F, cfg, "tr"); y = np.load(f"{SCR}/cache/y.npy")
G = to_device(D, y, "cpu")
fit, va = np.arange(0, F, 8), np.arange(F, 60_000, 2); yv = y[va]       # small subsets: fast
torch.set_num_threads(4)


class Killed(Exception):
    pass


def run(kill_after=None, store=None, c=None):
    saves = [0]
    def save(obj):
        buf = io.BytesIO(); torch.save(obj, buf); store["ck"] = buf.getvalue(); saves[0] += 1
        if kill_after is not None and saves[0] == kill_after:
            raise Killed()
    def load():
        return torch.load(io.BytesIO(store["ck"]), weights_only=False) if store.get("ck") else None
    return run_seed(D, G, fit, c, 0, va, yv, dev="cpu", tag="t", log=lambda *a: None, ckpt_save=save, ckpt_load=load)


for mode, c, kills in [("ssl", cfg, [1, 3, 4]), ("sup", {**cfg, "ssl": False, "epochs_sup": 3}, [1, 2])]:
    ref, pref, _ = run(store={}, c=c)
    for k in kills:                                   # ssl: mid-joint, at the joint->ft boundary, mid-ft
        st = {}
        try:
            run(kill_after=k, store=st, c=c); raise SystemExit(f"kill_after={k} did not fire")
        except Killed:
            pass
        res, pres, _ = run(store=st, c=c)
        a = [(h["phase"], h["epoch"], round(h["bce"], 6), round(h["auc"], 6)) for h in ref["hist"]]
        b = [(h["phase"], h["epoch"], round(h["bce"], 6), round(h["auc"], 6)) for h in res["hist"]]
        assert a == b, f"{mode} kill_after={k}: history differs: {a} vs {b}"
        assert np.array_equal(pref, pres) and ref["best"] == res["best"], f"{mode} kill_after={k}: best preds differ"
        print(f"{mode}: kill after checkpoint {k}: resumed run identical ({res['best']}, auc {res['auc']:.5f})", flush=True)
    print(f"{mode} RESUME OK;", [(h["phase"], h["epoch"], round(h["auc"], 4)) for h in ref["hist"]], flush=True)
