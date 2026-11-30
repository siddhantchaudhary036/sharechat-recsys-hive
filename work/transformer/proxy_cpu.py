"""Free local proxy of a GPU wave (CPU, this laptop): same _prepare / tokens / training loop as the Modal run, but a
smaller model (d 64, 3 blocks) on a random 120k-row slice of the K3 fit window, validated on a random 60k slice of
K3's validation window. Also scores the same 60k rows of the local XGB and TabM-v0 K3 fold preds (out/nn) so the
proxy is anchored and its blend delta can be read.
WEAK evidence by design: Layer 6's SSL gain is a regularisation effect whose size depends on data size vs capacity,
so a proxy can only (a) catch configs that do not learn at all, (b) show curve shapes, (c) pre-rank arms coarsely.
Memory: after _prepare only the 180k used rows are kept (~1 GB instead of 7.7 GB for all 1.54M), so the proxy can
share this laptop with other jobs (two proxy runs died at the Windows commit limit while holding every row).
Usage (from work/transformer/):  python -u proxy_cpu.py <cache_dir> <out_json> <config>[@seed] [...]
  e.g. tf_ssl tf_sup@1   (default seed 0; results keyed "<config>" for seed 0, "<config>@<seed>" otherwise)
  <cache_dir> = Modal-volume layout (cache/, nn/cache/tr_time.npy), e.g. hard links to out/sid (see LOG entry).
"""
import os, sys, json, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import tf_data
from tf_train import DEFAULT, run_seed, to_device, auc
from configs import CONFIGS

PROXY = dict(d=64, layers=3, heads=4, ff=128, head_hidden=64, proj_dim=32, batch=1024, warmup=100, warmup_ft=30,
             attn_dropout=False,              # CPU-only: attention-dropout RNG costs ~1 s/call here; on in GPU runs
             epochs_joint=8, patience_joint=2, epochs_ft=3, patience_ft=1, epochs_sup=8, patience_sup=2, max_minutes=150,
             floor=(), kill_ref=None)   # the configs' early-kill floors are calibrated for the full-size GPU model, not
                                        # this proxy (they killed proxy tf_ssl at joint@6 0.788 while still rising)
N_FIT, N_VA, FOLD = 120_000, 60_000, "K3"


def main():
    cache, out_json, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    tf_data.V = cache; tf_data.OUT = f"{cache}/nn"
    torch.set_num_threads(os.cpu_count() // 2 or 1)
    t0 = time.time(); F = tf_data.SCHEMES[FOLD]
    from proxy_blend import compact, rows         # shared 180k-row cache (npz): one prep for proxy + blend check
    Z = compact(cache); y = Z["y"]; N = len(np.load(f"{cache}/cache/y.npy", mmap_mode="r"))
    _, va_abs = rows(N); va_pos = va_abs - F
    D = dict(X=Z["X"], Emb=Z["Emb"], embnull=Z["embnull"], cats=Z["cats"], edges=Z["edges"], miss_idx=Z["miss_idx"],
             card=[int(c) for c in Z["card"]], names=[str(n) for n in Z["names"]], cat_cols=list(Z["cat_cols"]))
    fit, va = np.arange(N_FIT), np.arange(N_FIT, N_FIT + N_VA); yv = y[va]
    refs = {}
    for k, p in [("xgb", f"{ROOT}/out/nn/xgb_ref/43ac4112__{FOLD}_va.npy"), ("tabm_v0", f"{ROOT}/out/nn/W1/v0__{FOLD}_va.npy")]:
        if os.path.exists(p):
            a = np.load(p); assert len(a) == N - F; refs[k] = a[va_pos]
    G = to_device(D, y, "cpu")
    print(f"prepared {D['X'].shape} in {time.time()-t0:.0f}s | refs on the same rows:",
          {k: round(auc(yv, v), 5) for k, v in refs.items()}, flush=True)
    out = json.load(open(out_json)) if os.path.exists(out_json) else {}
    for key in names:
        nm, seed = (key.split("@")[0], int(key.split("@")[1])) if "@" in key else (key, 0)
        if key in out:
            print("done already:", key); continue
        c = {**DEFAULT, **CONFIGS[nm], **PROXY}
        c.pop("grouping", None)
        if CONFIGS[nm].get("grouping", "chunk").startswith("corr"):
            c["raw_groups"] = json.load(open(f"{HERE}/results/corr_groups.json"))[CONFIGS[nm]["grouping"][4:]]
        t1 = time.time()
        res, pv, _ = run_seed(D, G, fit, c, seed, va, yv, dev="cpu", tag=f"proxy {key}")
        sp = res.pop("_snap_pred", None)
        os.makedirs(f"{HERE}/results/proxy_preds", exist_ok=True)       # per-run valid preds: seed/snapshot bags later
        np.save(f"{HERE}/results/proxy_preds/{key}.npy", pv.astype(np.float32))
        if sp is not None:
            np.save(f"{HERE}/results/proxy_preds/{key}_snap.npy", sp.astype(np.float32))
        bl = {k: dict(corr=float(np.corrcoef(v, pv)[0, 1]),
                      best_delta=max(auc(yv, (1 - w) * v + w * pv) for w in np.arange(0.1, 1.0, 0.1)) - auc(yv, v))
              for k, v in refs.items()}
        out[key] = dict(auc=res["auc"], best=res["best"], snap=res["snap"], phase_best=res["phase_best"], blend=bl, seed=seed,
                       refs={k: auc(yv, v) for k, v in refs.items()}, hist=res["hist"], n_tokens=res["n_tokens"],
                       n_params=res["n_params"], minutes=(time.time() - t1) / 60, proxy=PROXY, n_fit=N_FIT, n_va=N_VA)
        json.dump(out, open(out_json, "w"), indent=1, default=float)
        print(f"== {key}: snap {res['snap']} | auc {res['auc']:.5f} best {res['best']} blend {bl} {(time.time()-t1)/60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
