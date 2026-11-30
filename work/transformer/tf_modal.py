# transformer path: Modal app "tf-pipeline" (Claude Code, 2026-11-23).
# Reads the nn-pipeline volume read-only (/vol/cache = sid's array cache, /vol/nn/cache = exact time features,
# /vol/results/CV = sid's XGB fold preds, /vol/nn/results/W2 = TabM bins32 fold preds); writes ONLY under /vol/tf/.
#   prep_cache(specs) CPU-only: runs the CPU-bound _prepare (~4 min) and stores the arrays on the volume, so GPU
#                    containers load them instead of idling a GPU through numpy (COMPUTE.md: split CPU phases off).
#   run_jobs(jobs)   ONE GPU container runs a list of jobs strictly in order (COMPUTE.md: one GPU job at a time, no
#                    CPU-side queue container either). Prepared data is reused across consecutive jobs with the same
#                    fold + input knobs (prep is ~2-4 min of a ~10 min job). Idempotent + retried on preemption:
#                    finished jobs are skipped, an interrupted seed resumes from its per-epoch checkpoint.
#   job = {"fn": "train_fold", "cfg": {...}}  one config x one walk-forward fold x seeds -> result JSON + val preds
#       | {"fn": "final_fit",  "cfg": {...}}  all train rows, fixed epochs per phase -> test preds + CSV (never submitted)
# The job bodies (_train / _final) are plain functions with the device picked at run time, so test_wrapper.py runs
# them end to end on a CPU with a local fake volume.
# Deploy (from work/transformer/):  $env:MODAL_PROFILE="<profile>"; $env:MODAL_IMAGE_BUILDER_VERSION="2025.06";
#                                   modal deploy tf_modal.py
import os, json, time, gc, traceback
import modal

APP_NAME = os.environ.get("TF_APP", "tf-pipeline")
VOL_NAME = os.environ.get("NN_VOL", "sid-sharechat")
# COMPUTE.md right-sizing: default to the cheapest card that fits (L4, 24 GB). Data on device ~6.3 GB (X fp32 4.9 +
# E bf16 1.4); SSL activations at batch 4096 ~12-14 GB (estimate). The first (smoke) job logs sec/epoch and peak GPU GB;
# the job is memory-bandwidth-bound (0.6 PFLOP/epoch at d 128), so redeploy with TF_GPU=H100 only if the measured L4
# $/epoch exceeds the H100 projection (bandwidth 11x for 4.9x the price). The GPU type is fixed at deploy time.
# Fallback list (cheapest first, all >= 24 GB): an L4 request sat PENDING for 15+ min on 2026-11-24 (capacity) while
# CPU containers started in seconds. The card actually used is logged per epoch (sec, gpu_gb) via the job JSON.
GPU = os.environ.get("TF_GPU", "L4,A10G,L40S")
GPU_SPEC = GPU.split(",") if "," in GPU else GPU
app = modal.App(APP_NAME)
if not modal.is_local():
    # import torch at container start, never inside an input: on 2026-11-24 a cancelled input interrupted torch's first
    # import mid-way; the next input reused that container and every `import torch` raised "Trying to override a python
    # impl ... aten::broadcast_tensors" (then SIGSEGV)
    import torch  # noqa: F401
vol = modal.Volume.from_name(VOL_NAME)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.6.0", "numpy==2.2.6", "pandas==2.2.3", "pyarrow==19.0.1", "scikit-learn==1.6.1")
         .env({"NN_VOL": VOL_NAME, "TF_GPU": GPU})
         .add_local_python_source("tf_data", "tf_model", "tf_train"))

V = "/vol"
TF = f"{V}/tf"
TABM_REF = "nn/results/W2/bins32__{fold}_va.npy"      # nn-pipeline champion after W2 (4-fold 0.83903)
INPUT_KNOBS = ("n_bins", "use_eng", "use_raw_emb", "eng2", "sid_blocks", "ids", "id_min", "cat_min", "top_flag")
PREP_ARRAYS = ("X", "Emb", "embnull", "cats", "edges", "miss_idx", "is_top")
_PREP = {}                                            # in-container cache: (F, part, knobs) -> (D, G)


def _p(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _dev():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, default=float, indent=1)


def _cfg_hash(cfg):
    """Identity of the training-relevant config: checkpoints from a different config are never reused.
    Early-kill knobs are excluded (they decide when to stop, not what is trained)."""
    import hashlib
    skip = {"wave", "name", "fold", "force", "floor", "kill_ref", "kill_margin", "kill_after"}
    return hashlib.md5(json.dumps({k: v for k, v in sorted(cfg.items()) if k not in skip}, sort_keys=True,
                                  default=str).encode()).hexdigest()[:10]


def _ckpt_fns(path):
    """(save, load) for one seed's training state. Atomic write + vol.commit: a killed container loses <= 1 epoch."""
    import torch
    def save(obj):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(obj, path + ".tmp"); os.replace(path + ".tmp", path); vol.commit()
    def load():
        return torch.load(path, map_location="cpu", weights_only=False) if os.path.exists(path) else None
    return save, load


def _clear(CK):
    import shutil
    if os.path.isdir(CK):
        shutil.rmtree(CK); vol.commit()


def _prep_dir(F, part, cfg):
    import hashlib
    h = hashlib.md5(json.dumps({k: cfg[k] for k in INPUT_KNOBS}, sort_keys=True, default=str).encode()).hexdigest()[:10]
    return f"{TF}/prep/{part}_{F}_{h}"


def _prepare_or_load(F, cfg, part, save=False):
    """tf_data._prepare, or its stored output from prep_cache (identical arrays; meta.json is written last)."""
    import numpy as np, tf_data
    d = _prep_dir(F, part, cfg)
    if os.path.exists(f"{d}/meta.json"):
        t0 = time.time(); D = json.load(open(f"{d}/meta.json"))
        for k in PREP_ARRAYS:
            D[k] = np.load(f"{d}/{k}.npy") if os.path.exists(f"{d}/{k}.npy") else None   # None: e.g. use_raw_emb=False
        _p("loaded cached prep", d, f"{time.time()-t0:.0f}s"); return D
    D = tf_data._prepare(F, cfg, part)
    if save:
        os.makedirs(d, exist_ok=True)
        for k in PREP_ARRAYS:
            if D[k] is not None:
                np.save(f"{d}/{k}.npy", np.asarray(D[k]))
        _save_json(f"{d}/meta.json", {k: v for k, v in D.items() if k not in PREP_ARRAYS})
        vol.commit()
    return D


def _prepared(F, cfg, part, y):
    """(D, G) for train rows [0, F) statistics applied to `part`, reused across jobs with the same input knobs.
    Host copies of the big arrays are dropped once they are on the device."""
    from tf_train import to_device
    key = (F, part, json.dumps({k: cfg[k] for k in INPUT_KNOBS + ("emb_bf16",)}, sort_keys=True, default=str))
    if key not in _PREP:
        for k in [k for k in _PREP if k[0] != F or k[2] != key[2]]:   # keep at most one fold's tr (+ te) resident
            del _PREP[k]
        gc.collect()
        try:
            import torch; torch.cuda.empty_cache()
        except Exception:
            pass
        t0 = time.time(); D = _prepare_or_load(F, cfg, part)
        G = to_device(D, y if part == "tr" else None, _dev(), cfg.get("emb_bf16", True)); D["X"] = None; D["Emb"] = None; gc.collect()
        _PREP[key] = (D, G)
        _p("prepared", part, F, "inputs", len(D["names"]), "card", D["card"], f"{(time.time()-t0)/60:.1f} min",
           "| device", __import__("torch").cuda.get_device_name(0) if _dev() == "cuda" else "cpu")
    else:
        _p("reusing prepared", part, F)
    return _PREP[key]


def _blends(yv, pt, refs):
    """Probability-average blends of the transformer (pt) with each reference leg and with both (fixed weight grid)."""
    import numpy as np
    from tf_train import auc
    out = {}
    for k, pr in refs.items():
        g = {f"w{w:.1f}": auc(yv, (1 - w) * pr + w * pt) for w in np.round(np.arange(0.1, 1.0, 0.1), 1)}
        out[k] = dict(auc=auc(yv, pr), corr=float(np.corrcoef(pr, pt)[0, 1]), blend=g, best_w=max(g, key=g.get),
                      best_delta_vs_ref=max(g.values()) - auc(yv, pr))
    if len(refs) == 2:
        px, pm = refs["xgb"], refs["tabm"]
        g = {}
        for wt in np.round(np.arange(0.0, 0.81, 0.1), 1):
            for wx in np.round(np.arange(0.0, 0.51, 0.1), 1):
                if wt + wx <= 1.0:
                    g[f"t{wt:.1f}_x{wx:.1f}"] = auc(yv, wt * pt + wx * px + (1 - wt - wx) * pm)
        out["three_way"] = dict(grid=g, best=max(g, key=g.get),
                                best_delta_vs_tabm_xgb=max(g.values()) - max(v for k, v in g.items() if k.startswith("t0.0")))
    return out


def _train(cfg):
    """One config x one walk-forward fold x seeds. Never raises: errors are written to the result JSON."""
    import numpy as np, torch
    import tf_data
    from tf_train import DEFAULT, run_seed, auc
    cfg = {**DEFAULT, **cfg}
    wave, name, fold = cfg.get("wave", "adhoc"), cfg["name"], cfg["fold"]
    res_path = f"{TF}/results/{wave}/{name}__{fold}.json"
    if os.path.exists(res_path) and not cfg.get("force"):
        r = json.load(open(res_path))
        if r.get("status") == "ok":
            _p("exists, skip", res_path); return r
    CK = f"{TF}/ckpt/{wave}/{name}__{fold}/{_cfg_hash(cfg)}"
    if cfg.get("force"):
        _clear(CK)
    t0 = time.time(); dev = _dev()
    try:
        M = tf_data._meta(); N = M["n_tr"]; F = tf_data.SCHEMES[fold]
        y = np.load(f"{V}/cache/y.npy").astype(np.float32)
        D, G = _prepared(F, cfg, "tr", y)
        fit, va = np.arange(F), np.arange(F, N)
        if cfg["smoke"]:
            r = np.random.default_rng(0)
            fit = np.sort(r.choice(fit, cfg["smoke"], replace=False)); va = np.sort(r.choice(va, cfg["smoke"], replace=False))
        meta_in = dict(n_inputs=len(D["names"]), card=D["card"])
        is_top = D["is_top"]
        yv = y[va]; runs, preds, snaps = [], [], []
        for seed in cfg["seeds"]:
            done = f"{CK}/s{seed}_done.json"
            if os.path.exists(done):
                runs.append(json.load(open(done))); preds.append(np.load(f"{CK}/s{seed}_pred.npy"))
                if os.path.exists(f"{CK}/s{seed}_snap.npy"):
                    snaps.append(np.load(f"{CK}/s{seed}_snap.npy"))
                continue
            sv, ld = _ckpt_fns(f"{CK}/s{seed}.pt")
            r, pv, model = run_seed(D, G, fit, cfg, seed, va, yv, dev=dev, tag=f"{name} {fold}", log=_p,
                                    ckpt_save=sv, ckpt_load=ld)
            sp = r.pop("_snap_pred", None)
            if sp is not None:
                np.save(f"{CK}/s{seed}_snap.npy", sp.astype(np.float32)); snaps.append(sp)
            np.save(f"{CK}/s{seed}_pred.npy", pv.astype(np.float32)); _save_json(done, r)
            if os.path.exists(f"{CK}/s{seed}.pt"):
                os.remove(f"{CK}/s{seed}.pt")
            vol.commit()
            runs.append(r); preds.append(pv); del model
            if dev == "cuda":
                torch.cuda.empty_cache()
            if r.get("killed"):                          # a killed arm does not spend more seeds
                _p(name, fold, "killed -> remaining seeds skipped"); break
        pm = np.mean(preds, 0).astype(np.float32); it = is_top[va]
        res = dict(status="ok", name=name, wave=wave, fold=fold, F=F, n_fit=int(len(fit)), n_valid=int(len(va)),
                   auc=auc(yv, pm), auc_seeds=[r["auc"] for r in runs], best=[r["best"] for r in runs],
                   auc_snap=auc(yv, np.mean(snaps, 0)) if snaps and len(snaps) == len(preds) else None,
                   snap_best=[r.get("snap", {}).get("best") for r in runs],
                   killed=[r.get("killed") for r in runs],
                   auc_top_author=auc(yv[it], pm[it]), auc_rest=auc(yv[~it], pm[~it]),
                   n_tokens=runs[0]["n_tokens"], n_params=runs[0]["n_params"], **meta_in,
                   runs=runs, cfg=cfg, minutes=(time.time() - t0) / 60)
        if not cfg["smoke"]:
            refs = {}
            for k, pth in [("xgb", tf_data.XGB_REF), ("tabm", TABM_REF)]:
                fp = f"{V}/{pth.format(fold=fold)}"
                if os.path.exists(fp):
                    a = np.load(fp)
                    if len(a) == len(va):
                        refs[k] = a
            if refs:
                res["blend"] = _blends(yv, pm, refs)
                if res["auc_snap"] is not None:
                    res["blend_snap"] = _blends(yv, np.mean(snaps, 0), refs)
        os.makedirs(f"{TF}/results/{wave}", exist_ok=True)
        np.save(f"{TF}/results/{wave}/{name}__{fold}_va.npy", pm)
        if res["auc_snap"] is not None:
            np.save(f"{TF}/results/{wave}/{name}__{fold}_snap_va.npy", np.mean(snaps, 0).astype(np.float32))
    except Exception:
        res = dict(status="error", name=name, wave=wave, fold=fold, cfg=cfg, error=traceback.format_exc(),
                   minutes=(time.time() - t0) / 60)
        _p(res["error"])
    _save_json(res_path, res); vol.commit()
    return res


def _final(cfg):
    """Full-train refit with fixed epochs per phase (cfg final_joint / final_ft / final_sup, chosen from CV), seeds
    averaged. Preprocessing statistics are fit on all train rows; test rows are only transformed (same code path).
    Writes /vol/tf/sub/<name>.csv for the human. Never submits."""
    import numpy as np, pandas as pd, torch, hashlib
    import tf_data
    from tf_train import DEFAULT, run_seed, predict
    cfg = {**DEFAULT, **cfg}; name = cfg["name"]; t0 = time.time(); dev = _dev()
    need = ["final_joint", "final_ft"] if cfg["ssl"] else ["final_sup"]          # no silent 20+6-epoch fallback:
    assert all(cfg.get(k) for k in need), f"final_fit needs explicit CV-derived epochs: {need}"   # path-review 1.5
    if os.path.exists(f"{TF}/sub/{name}.json") and not cfg.get("force"):
        _p("exists, skip", name); return json.load(open(f"{TF}/sub/{name}.json"))
    CK = f"{TF}/ckpt/FINAL/{name}/{_cfg_hash(cfg)}"
    if cfg.get("force"):
        _clear(CK)
    M = tf_data._meta(); N = M["n_tr"]
    y = np.load(f"{V}/cache/y.npy").astype(np.float32)
    D, G = _prepared(N, cfg, "tr", y); Dt, Gt = _prepared(N, cfg, "te", None)
    assert D["names"] == Dt["names"] and D["card"] == Dt["card"], "train/test preprocessing mismatch"
    gte = torch.arange(M["n_te"], device=dev)
    os.makedirs(CK, exist_ok=True)                     # the epoch hook writes here before the first checkpoint
    preds, runs = [], []
    for seed in cfg["seeds"]:
        done = f"{CK}/s{seed}_done.json"
        if os.path.exists(done):
            runs.append(json.load(open(done))); preds.append(np.load(f"{CK}/s{seed}_test.npy")); continue
        sv, ld = _ckpt_fns(f"{CK}/s{seed}.pt")
        k_snap = max(1, min(int(cfg["final_snap"]), _phases_last(cfg)))

        def hook(model, info, seed=seed):              # last k epochs of the last phase -> test preds on the volume
            if k_snap > 1 and info["pi"] == info["n_phases"] - 1 and info["ep"] > info["max_ep"] - k_snap:
                np.save(f"{CK}/s{seed}_ep{info['ep']}_test.npy", predict(model, Gt, gte, dev).astype(np.float32))
        r, _, model = run_seed(D, G, np.arange(N), cfg, seed, dev=dev, tag=f"FINAL {name}", log=_p,
                               ckpt_save=sv, ckpt_load=ld, epoch_hook=hook)
        r.pop("_snap_pred", None)
        assert not r["out_of_time"], f"final fit hit max_minutes ({cfg['max_minutes']}) before its fixed epochs"
        p = predict(model, Gt, gte, dev)
        k = min(1000, M["n_te"]); rev = torch.arange(k - 1, -1, -1, device=dev)   # row-order invariance, before persisting
        assert np.allclose(predict(model, Gt, rev, dev)[::-1], p[:k], atol=2e-3), "row-order dependence"
        if k_snap > 1:                                 # files written before each epoch's checkpoint -> resume-safe
            last = _phases_last(cfg)
            snap_files = [f"{CK}/s{seed}_ep{e}_test.npy" for e in range(last - k_snap + 1, last + 1)]
            assert np.allclose(np.load(snap_files[-1]), p, atol=1e-6), "last snapshot file != final model"
            p = np.mean([np.load(f) for f in snap_files], 0)
            r["final_snap_epochs"] = [os.path.basename(f) for f in snap_files]
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, f"{CK}/s{seed}_model.pt")   # merge: keep full-fit weights
        np.save(f"{CK}/s{seed}_test.npy", p.astype(np.float32)); _save_json(done, r)
        if os.path.exists(f"{CK}/s{seed}.pt"):
            os.remove(f"{CK}/s{seed}.pt")
        vol.commit()
        preds.append(p); runs.append(r); del model
        if dev == "cuda":
            torch.cuda.empty_cache()
    pm = np.mean(preds, 0).astype(np.float64)
    ids = np.load(f"{V}/cache/te_id.npy", allow_pickle=True)
    assert len(ids) == len(pm) and np.isfinite(pm).all() and ((pm >= 0) & (pm <= 1)).all()
    os.makedirs(f"{TF}/sub", exist_ok=True)
    np.save(f"{TF}/sub/{name}_test.npy", pm.astype(np.float32))
    path = f"{TF}/sub/{name}.csv"
    pd.DataFrame({"id": ids, "watched": pm}).to_csv(path, index=False)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    res = dict(status="ok", name=name, rows=int(len(pm)), mean=float(pm.mean()),
               seed_corr=float(np.corrcoef(preds)[0, 1]) if len(preds) > 1 else None,
               sha256=sha, runs=runs, cfg=cfg, minutes=(time.time() - t0) / 60)
    _save_json(f"{TF}/sub/{name}.json", res); vol.commit()
    return res


def _phases_last(cfg):
    from tf_train import _phases
    return _phases(cfg, final=True)[-1][5]


def _run_jobs(jobs):
    out = []
    for j in jobs:
        tag = f'{j["fn"]} {j["cfg"].get("wave", "")}/{j["cfg"]["name"]}__{j["cfg"].get("fold", "")}'
        try:
            r = (_final if j["fn"] == "final_fit" else _train)(j["cfg"])
            out.append(dict(job=tag, status=r.get("status"), auc=r.get("auc"), killed=r.get("killed"),
                            minutes=r.get("minutes")))
        except Exception:
            out.append(dict(job=tag, status="error", error=traceback.format_exc()[-1500:]))
        _p("job done:", out[-1])
        _save_json(f"{TF}/queue_last.json", out); vol.commit()
    return out


@app.function(image=image, volumes={V: vol}, cpu=4, memory=49152, timeout=2 * 3600, max_containers=1)
def prep_cache(specs: list):
    """CPU-only. specs = [{"F": int | None (FULL), "part": "tr"|"te", "cfg": {...input knobs}}]. Idempotent."""
    vol.reload()
    return _prep_cache(specs)


def _prep_cache(specs):
    from tf_train import DEFAULT
    import tf_data
    out = []
    for sp in specs:
        cfg = {**DEFAULT, **sp.get("cfg", {})}
        F = sp["F"] or tf_data._meta()["n_tr"]
        d = _prep_dir(F, sp["part"], cfg)
        if not os.path.exists(f"{d}/meta.json"):
            t0 = time.time(); _prepare_or_load(F, cfg, sp["part"], save=True)
            _p("cached", d, f"{(time.time()-t0)/60:.1f} min")
        out.append(d)
    return out


# memory: training holds ~8 GB of host arrays during prep (tr) and ~14 GB for the final fit (tr + te); Modal bills
# max(request, use), so the request is sized to that, not to the 128 GB of earlier drafts. cpu: prep is numpy-bound.
# max_containers: 1 by default (one GPU per workspace). TF_MAXC=2 only on modal-acct-k (Siddhant's 2-GPU
# exception, 2026-11-24), and only for independent units of the same config (other folds / seeds), never 2 variants.
@app.function(image=image, gpu=GPU_SPEC, volumes={V: vol}, cpu=4, memory=49152, timeout=8 * 3600,
              max_containers=int(os.environ.get("TF_MAXC", "1")),
              retries=modal.Retries(max_retries=2, initial_delay=30.0))
def run_jobs(jobs: list):
    """COMPUTE.md serialization rule: this one container is the only job; it runs `jobs` strictly in order."""
    vol.reload()
    return _run_jobs(jobs)
