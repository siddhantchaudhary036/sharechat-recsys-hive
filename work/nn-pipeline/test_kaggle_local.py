"""End-to-end CPU test of the Kaggle port: runs the EXACT generated kernel scripts on a tiny parquet slice.

  python test_kaggle_local.py <dir with raw/train.parquet + raw/test.parquet>

1. cache kernel script  -> sid-layout cache + time features
2. train kernel script  -> c4 and c4_hct on a tiny V2 fold, run serially in one process (prep reused)
3. final kernel script  -> test predictions + CSV, row-order invariance assert
4. checkpoint resume    -> 2 epochs straight == 1 epoch, stop, resume to 2 (bit-identical predictions)
5. relaunch idempotency -> re-running the train script skips the finished jobs
"""
import os, sys, json, subprocess, shutil, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
T = os.path.abspath(sys.argv[1])
ENV = dict(os.environ, NN_LOCAL="1", NN_V=T, NN_RAW=f"{T}/raw", NN_OUT=f"{T}/nn", NN_XCACHE=f"{T}/nn/cache",
           NN_SCHEMES=json.dumps({"V2": 20000, "FULL": None}), PYTHONIOENCODING="utf-8")
SMALL = dict(k=4, width=64, epochs=2, seeds=[0], patience=1, warmup=10)


def run(spec, tag):
    import kaggle_launch
    p = os.path.join(T, f"kernel_{tag}.py")
    open(p, "w", encoding="utf-8").write(kaggle_launch.script(spec))
    r = subprocess.run([sys.executable, p], env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(f"--- {tag}: exit {r.returncode}\n" + "\n".join(r.stdout.splitlines()[-8:]))
    if r.returncode:
        print(r.stderr[-3000:]); raise SystemExit(f"{tag} failed")
    return r.stdout


for d in ("cache", "nn"):
    shutil.rmtree(os.path.join(T, d), ignore_errors=True)

run({"mode": "cache"}, "cache")
assert os.path.exists(f"{T}/cache/meta.json") and os.path.exists(f"{T}/nn/cache/tr_time.npy")

jobs = [dict(fn="train_fold", config=c, name=c, wave="T", fold="V2", over=SMALL) for c in ("c4", "c4_hct")]
out = run({"mode": "train", "jobs": jobs}, "train")
assert "reusing prepared inputs" in out, "second job should reuse the prepared fold"
for c in ("c4", "c4_hct"):
    r = json.load(open(f"{T}/nn/results/T/{c}__V2.json"))
    assert r["status"] == "ok", r.get("error")
    print(f"  {c}: auc {r['auc']:.4f} n_fit {r['n_fit']} n_valid {r['n_valid']} hist keys {sorted(r['runs'][0]['hist'][0])}")
    assert len(np.load(f"{T}/nn/results/T/{c}__V2_va.npy")) == r["n_valid"]

out = run({"mode": "train", "jobs": jobs}, "train_again")
assert out.count("already done -> skip") == 2, "relaunch must skip finished jobs"

fin = [dict(fn="final_fit", config="c4", name="tiny_final", wave="FINAL", over=dict(SMALL, final_epochs=1, seeds=[0, 1]))]
run({"mode": "train", "jobs": fin}, "final")
r = json.load(open(f"{T}/nn/sub/tiny_final.json")); print("  final:", r["status"], r["rows"], round(r["mean"], 4))
assert r["rows"] == 12000

# 4. resume bit-identity, in-process
for k, v in ENV.items():
    os.environ[k] = v
import nn_modal as M
from configs import CONFIGS
cfg = {**M.DEFAULT, **CONFIGS["c4_hct"], **SMALL}
y = np.load(f"{T}/cache/y.npy").astype(np.float32)
D = M._prepare(20000, cfg, "tr"); G = M._to_gpu(D, y)
fit, va = np.arange(20000), np.arange(20000, 30000)
ck = f"{T}/nn/resume_test.pt"
if os.path.exists(ck):
    os.remove(ck)
_, pa_, _ = M._run_seed(D, G, fit, cfg, 0, 2, va, y[va], tag="straight")
_, _, _ = M._run_seed(D, G, fit, cfg, 0, 1, va, y[va], tag="part1", ckpt=ck)
_, pb_, _ = M._run_seed(D, G, fit, cfg, 0, 2, va, y[va], tag="resumed", ckpt=ck)
assert np.array_equal(pa_, pb_), f"resume not bit-identical: max diff {np.abs(pa_ - pb_).max()}"
print("  resume: bit-identical")

# 6. WSD fixed budget: exact step count, lr shape, final-weights scoring, resume bit-identity mid-cooldown
cw = {**M.DEFAULT, **CONFIGS["c4_wsd3"], **SMALL, "budget_ep": 2.5, "warmup": 3}
ck2 = f"{T}/nn/resume_wsd.pt"
if os.path.exists(ck2):
    os.remove(ck2)
ra, pa2, _ = M._run_seed(D, G, fit, cw, 0, 99, va, y[va], tag="wsd")
steps_ep = ra["steps_per_epoch"]; assert ra["steps"] == round(2.5 * steps_ep), (ra["steps"], steps_ep)
assert len(ra["hist"]) == 3 and ra["auc"] == ra["hist"][-1]["auc"] and "auc_oracle" in ra
assert abs(ra["hist"][-1]["lr_end_ep"] - cw["lr"] * (cw["lr_end"] + (1 - cw["lr_end"]) / max(1, ra["steps"] - int(ra["steps"] * 0.6)))) < 1e-9
from sklearn.metrics import roc_auc_score
assert abs(roc_auc_score(y[va], pa2) - ra["auc"]) < 1e-12, "returned preds must be the final weights"
_real_save = M._ckpt_save                                   # simulate a container kill right after epoch 1's checkpoint


class _Killed(Exception):
    pass


def _save_then_die(path, obj):
    _real_save(path, obj); raise _Killed()


M._ckpt_save = _save_then_die
try:
    M._run_seed(D, G, fit, cw, 0, 99, va, y[va], tag="wsd-killed", ckpt=ck2)
except _Killed:
    pass
M._ckpt_save = _real_save
rb, pb2, _ = M._run_seed(D, G, fit, cw, 0, 99, va, y[va], tag="wsd-resumed", ckpt=ck2)
assert np.array_equal(pa2, pb2) and rb["auc"] == ra["auc"], "WSD resume not bit-identical"
print(f"  wsd: steps {ra['steps']} (2.5 x {steps_ep}), final auc {ra['auc']:.4f} oracle {ra['auc_oracle']:.4f}, "
      f"lr by epoch {[round(h['lr_end_ep'], 6) for h in ra['hist']]}, resume bit-identical")
print("ALL OK")
