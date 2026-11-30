# merge-2: Modal app "merge-legs2" (Claude Code, merge path, 2026-11-24). Siddhant: run the retrieval (TabR) and dcnv2
# (DCN) recipes on the merge account, every model trained and tested on the same data as the blend's other legs.
# Reads the transformer's cached prep on the merge volume (identical arrays to TabM c5 / transformer tf_sup) read-only;
# writes ONLY under /vol/merge2/.
#   run_jobs(jobs)  ONE GPU container (COMPUTE.md: 1 GPU job at a time), jobs strictly in order.
#   job = {"leg": "dcn"|"tabr", "fold": "K1"|"V1"|"K3"|"V2"|"FULL", "seeds": [0, 1]}
#   Per seed and epoch: valid preds (folds) or test preds (FULL), weights, and a resumable checkpoint, each committed
#   to the volume as soon as it exists. Finished seeds are skipped on relaunch; a killed seed resumes from its last epoch.
# Deploy (from work/merge/):  $env:MODAL_PROFILE="modal-acct-k"; modal deploy legs2_modal.py
import os, json, time, traceback
from pathlib import Path
import modal

APP_NAME = "merge-legs2"
VOL_NAME = os.environ.get("NN_VOL", "tf-sharechat")
GPU = os.environ.get("LEGS_GPU", "L4,A10G,L40S")
PREP_HASH = "15ea1dd4d7"                       # transformer DEFAULT input knobs (n_bins 32, eng on, raw emb on)
SCHEMES = {"K1": 600_000, "V1": 800_000, "K3": 1_000_000, "V2": 1_150_000, "FULL": None}
HERE = Path(__file__).resolve().parent

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.6.0", "numpy==2.2.6", "scikit-learn==1.6.1", "pandas==2.2.3")
         .add_local_file(str(HERE.parent / "retrieval" / "retrieval_model.py"), "/root/retrieval_model.py")
         .add_local_python_source("legs2_core"))
V = os.environ.get("LEGS_VOL_ROOT", "/vol")   # tests point this at a local fake volume
OUT = f"{V}/merge2"


def _p(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, default=float, indent=1)
    os.replace(path + ".tmp", path)


_DATA = {}


def _inputs(F, dev):
    """(X_all_train_rows, y, Xte or None) on the device, from the fold's cached prep. One fold resident at a time."""
    import numpy as np, torch
    from legs2_core import quantile_inputs
    key = F
    if key not in _DATA:
        _DATA.clear(); torch.cuda.empty_cache() if dev == "cuda" else None
        t0 = time.time()
        d = f"{V}/tf/prep/tr_{F}_{PREP_HASH}"
        meta = json.load(open(f"{d}/meta.json"))
        X = np.load(f"{d}/X.npy", mmap_mode="r"); edges = np.load(f"{d}/edges.npy"); mi = np.load(f"{d}/miss_idx.npy")
        Xg = quantile_inputs(X, edges, mi, dev)
        y = torch.as_tensor(np.load(f"{V}/cache/y.npy").astype(np.float32), device=dev)
        Xte = None
        if F == 1_537_638:
            dt = f"{V}/tf/prep/te_{F}_{PREP_HASH}"
            assert json.load(open(f"{dt}/meta.json"))["names"] == meta["names"], "train/test column mismatch"
            Xte = quantile_inputs(np.load(f"{dt}/X.npy", mmap_mode="r"), edges, mi, dev)
        assert Xg.shape[0] == len(y) and bool(torch.isfinite(Xg).all())
        _DATA[key] = (Xg, y, Xte)
        _p(f"inputs F={F}: X {tuple(Xg.shape)} test {None if Xte is None else tuple(Xte.shape)} "
           f"({time.time()-t0:.0f}s) device {torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu'}")
    return _DATA[key]


def _job(job):
    import numpy as np, torch
    import legs2_core as C
    leg, fold, seeds = job["leg"], job["fold"], job["seeds"]
    cfg = {**(C.DCN_CFG if leg == "dcn" else C.TABR_CFG), **job.get("cfg", {})}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False          # exact fp32 like the CPU recipes
    N = 1_537_638; F = SCHEMES[fold] or N
    D = f"{OUT}/{leg}/{fold}"; os.makedirs(D, exist_ok=True)
    Xg, y, Xte = _inputs(F, dev)
    fit = torch.arange(F, device=dev); va = torch.arange(F, N, device=dev) if fold != "FULL" else fit[:0]
    t0 = time.time(); res = dict(leg=leg, fold=fold, F=F, n_valid=int(len(va)), cfg=cfg, seeds={})
    for seed in seeds:
        done = f"{D}/s{seed}_done.json"
        if os.path.exists(done):
            res["seeds"][seed] = json.load(open(done)); _p("skip done", leg, fold, seed); continue
        ck = f"{D}/s{seed}_ckpt.pt"

        def load(ck=ck):
            return torch.load(ck, map_location=dev, weights_only=False) if os.path.exists(ck) else None

        def save(st, ck=ck):
            torch.save(st, ck + ".tmp"); os.replace(ck + ".tmp", ck); vol.commit()

        def on_epoch(ep, pv, sd, extra, seed=seed):
            torch.save({"state_dict": sd, "cfg": cfg, "in_dim": int(Xg.shape[1]), **extra}, f"{D}/s{seed}_ep{ep}_model.pt")
            if pv is not None:
                np.save(f"{D}/s{seed}_ep{ep}_va.npy", pv.astype(np.float32))
            if Xte is not None:                                  # FULL: test preds of this epoch's model
                m = _rebuild(leg, cfg, int(Xg.shape[1]), sd, dev)
                idx = torch.arange(len(Xte), device=dev)
                if leg == "dcn":
                    pt = C.predict_dcn(m, Xte, idx)
                else:
                    br = extra["bank_rows"].to(dev); bank = C.build_bank(m, Xg[br], y[br]); pt = C.predict_tabr(m, Xte, idx, bank)
                    k = 512; rev = torch.arange(k - 1, -1, -1, device=dev)   # row-order / batch independence
                    assert np.allclose(C.predict_tabr(m, Xte, rev, bank)[::-1], pt[:k], atol=1e-5), "row-order dependence"
                np.save(f"{D}/s{seed}_ep{ep}_test.npy", pt.astype(np.float32))
            vol.commit()

        hist = C.run_seed(leg, cfg, Xg, y, fit, va, seed, dev, _p, load, save, on_epoch)
        r = dict(hist=hist, minutes=(time.time() - t0) / 60)
        _save_json(done, r)
        if os.path.exists(ck):
            os.remove(ck)
        vol.commit(); res["seeds"][seed] = r
        if dev == "cuda":
            torch.cuda.empty_cache()
    res["minutes"] = (time.time() - t0) / 60
    _save_json(f"{D}/result.json", res); vol.commit()
    return dict(leg=leg, fold=fold, status="ok",
                auc={s: [h["auc"] for h in r["hist"]] for s, r in res["seeds"].items()}, minutes=res["minutes"])


def _rebuild(leg, cfg, in_dim, sd, dev):
    import legs2_core as C
    from retrieval_model import RetrievalModel
    if leg == "dcn":
        m = C.DCNv2(in_dim, cfg["cross_layers"], cfg["cross_rank"], cfg["hidden"], cfg["dropout"], cfg["mode"])
    else:
        m = RetrievalModel(in_dim=in_dim, emb_dim=cfg["emb_dim"], hidden=cfg["hidden"], k=cfg["k"],
                           dropout=cfg["dropout"], mode="tabr")
    m.load_state_dict(sd); return m.to(dev).eval()


def _run_jobs(jobs):
    out = []
    for j in jobs:
        try:
            out.append(_job(j))
        except Exception:
            out.append(dict(leg=j["leg"], fold=j["fold"], status="error", error=traceback.format_exc()[-2000:]))
        _p("job done:", out[-1])
        _save_json(f"{OUT}/queue_last.json", out); vol.commit()
    return out


@app.function(image=image, gpu=GPU.split(",") if "," in GPU else GPU, volumes={"/vol": vol}, cpu=4, memory=32768,
              timeout=6 * 3600, max_containers=1, retries=modal.Retries(max_retries=2, initial_delay=30.0))
def run_jobs(jobs: list):
    """COMPUTE.md serialization rule: this one container is the only job; it runs `jobs` strictly in order."""
    vol.reload()
    return _run_jobs(jobs)
