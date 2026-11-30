"""Modal wrapper for n1b_core (N1b, report work/tabr/reports/N1b neighbour feature improvements.md).

ONE L4 container, max_containers=1, retries for the XGB 3.0.3 cuMemCreate flake; every kNN matrix, booster, pred and the
summary are checkpointed under /vol/tabr2/n1b/V2 (volume sid-sharechat on the launching profile; modal-acct-k since 25 Nov 17:25, bruno has no credit), so a retry resumes.
Modes:
  step0  shipped N1 (saved prune boosters, legacy features) under the pseudo-horizon fold     ~15 min, ~$0.2
  v2     step0 + arms A_past / B_pastH (V2, 2 seeds, boosters saved) + pseudo-horizon scoring ~70 min, ~$0.8
  armC   arm C (growth cols) on rule A or B, after v2 picks a rule                           ~25 min, ~$0.3
Deploy: MODAL_IMAGE_BUILDER_VERSION=2025.06 MODAL_PROFILE=modal-acct-k modal deploy work/tabr/n1b_modal.py
Launch (detached spawn; check no GPU job runs on any profile first): python work/tabr/n1b_modal.py launch v2
Evaluate on CPU afterwards: python work/tabr/n1b_eval.py
"""
import json, os, sys, time
import modal

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "sid"), HERE]
app = modal.App("tabr-n1b")
vol = modal.Volume.from_name("sid-sharechat")
tfvol = modal.Volume.from_name("tf-sharechat")          # krishna: byte-identical sid cache lives here (verified 25 Nov 17:45)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("xgboost==3.0.3", "numpy==2.2.6", "pandas==2.2.3", "pyarrow==19.0.1", "scikit-learn==1.6.1",
                      "optuna==4.2.1", "catboost==1.2.8", "torch==2.6.0")
         .add_local_python_source("sid_xgb_modal", "n1b_core"))
V = "/vol"; OUT = f"{V}/tabr2/n1b/V2"; PRUNE = f"{V}/tabr2/n1/V2"
_cfgp = os.path.join(HERE, "n1_base_cfg.json")
CFG = json.load(open(_cfgp)) if os.path.exists(_cfgp) else None      # local launcher only; the container gets cfg as an argument


def _link_work(work="/work"):
    """/work/cache/* -> /tf/cache/* (read-only cache on krishna's tf-sharechat), /work/feat and /work/results -> /vol.
    Falls back to /vol/cache when /tf/cache is absent (e.g. a profile whose sid-sharechat volume has the cache)."""
    src_cache = "/tf/cache" if os.path.isdir("/tf/cache") else f"{V}/cache"
    os.makedirs(f"{work}/cache", exist_ok=True)
    for f in os.listdir(src_cache):
        if not os.path.exists(f"{work}/cache/{f}"):
            os.symlink(f"{src_cache}/{f}", f"{work}/cache/{f}")
    for d in ("feat", "results"):
        if not os.path.exists(f"{work}/{d}"):
            os.symlink(f"{V}/{d}", f"{work}/{d}")
    return work


@app.function(image=image, gpu="L4", volumes={V: vol, "/tf": tfvol}, cpu=8, memory=98304, timeout=4 * 3600, max_containers=1,
              retries=modal.Retries(max_retries=3, initial_delay=5.0))
def run(cfg: dict, mode: str = "v2", c_rule: str = "B"):
    import numpy as np, torch
    import sid_xgb_modal as S, n1b_core as C
    vol.reload(); os.makedirs(OUT, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    last = [time.time()]

    def log(*a):
        print(time.strftime("%H:%M:%S"), *a, flush=True)
        if time.time() - last[0] > 120:                       # checkpoint the volume every ~2 min of progress
            vol.commit(); last[0] = time.time()

    work = _link_work()                                     # sid reads {V}/cache from tf-sharechat, feat/results from sid-sharechat
    S.V = work
    D = S._prepare(cfg); params = S._base_params(cfg)
    gain = list(json.load(open(f"{V}/results/CV/1771ead8__V2.json"))["top_gain"])
    E = np.load(f"{work}/cache/tr_emb.npy", mmap_mode="r")
    log("start", mode, "rows", len(D["y"]), "F", D["F"], "dev", dev)
    summary = C.run_core(D, cfg, params, S, E, gain, OUT, dev, mode=mode, prune_dir=PRUNE, c_rule=c_rule, log=log)
    vol.commit(); log("done", json.dumps(summary, default=float)[:2000]); return summary


@app.function(image=image, gpu="L4", volumes={V: vol, "/tf": tfvol}, cpu=8, memory=49152, timeout=5 * 3600,
              max_containers=1, retries=modal.Retries(max_retries=3, initial_delay=5.0))
def run_full(cfg: dict, rule: str, rounds: int, kind: str = "std"):
    return _full_body(cfg, rule, rounds, kind)


@app.function(image=image, gpu="H100", volumes={V: vol, "/tf": tfvol}, cpu=8, memory=49152, timeout=5 * 3600,
              max_containers=2, retries=modal.Retries(max_retries=2, initial_delay=5.0))
def run_full_h100(cfg: dict, rule: str, rounds: int, kind: str = "std"):
    """Same full fit on an H100 (Siddhant 20:40: low on time, spend GPU money; L4 queue was stuck for arm A)."""
    return _full_body(cfg, rule, rounds, kind)


def _full_body(cfg: dict, rule: str, rounds: int, kind: str = "std"):
    """Memory: peak ~22 GB (X 4.9 + Xt 3.3 + stacked train 5.7 + stacked test 3.8 + kNN mats / keys ~3); 40 GB requested.
    L4 only: the 20:13 [L4, A10G, T4] launch segfaulted importing torch (non-L4 node, most likely); 48 GB requested
    (the 19:57 L4 + 128 GB launch sat unscheduled).
    N1b full fit of one V2 arm: all train rows, test preds -> /vol/tabr2/n1b/FULL_{rule}_{kind}/n1b.csv (+ boosters).
    Separate folders per arm, so the A and B full fits may run at the same time (one-GPU rule lifted 25 Nov 16:50)."""
    import numpy as np, torch
    import sid_xgb_modal as S, n1b_core as C
    vol.reload(); work = _link_work(); S.V = work
    dev = "cuda" if torch.cuda.is_available() else "cpu"; last = [time.time()]

    def log(*a):
        print(time.strftime("%H:%M:%S"), *a, flush=True)
        if time.time() - last[0] > 120:
            vol.commit(); last[0] = time.time()

    X, names, cats = S._load_matrix("FULL", cfg["blocks"], cfg.get("drop"), "tr")
    Xt, names_t, _ = S._load_matrix("FULL", cfg["blocks"], cfg.get("drop"), "te"); assert names_t == names
    y = np.load(f"{work}/cache/y.npy").astype(np.float32)
    ttr = np.load(f"{work}/cache/tr_tms.npy").astype(np.float64) / 3.6e6; tte = np.load(f"{work}/cache/te_tms.npy").astype(np.float64) / 3.6e6
    Etr = np.load(f"{work}/cache/tr_emb.npy", mmap_mode="r"); Ete = np.load(f"{work}/cache/te_emb.npy", mmap_mode="r")
    ids = np.load(f"{work}/cache/te_id.npy", allow_pickle=True)
    gain = list(json.load(open(f"{V}/results/CV/1771ead8__V2.json"))["top_gain"])
    params = S._base_params(cfg); out = f"{V}/tabr2/n1b/FULL_{rule}_{kind}"   # per-arm folder: A and B full fits can run in parallel
    res = C.run_full_core(X, Xt, names, cats, y, ttr, tte, Etr, Ete, ids, gain, cfg, params, rule, rounds, out, dev, kind=kind, log=log)
    vol.commit(); log(res); return res


if __name__ == "__main__" and len(sys.argv) > 3 and sys.argv[1] == "full":     # python n1b_modal.py full <A|B> <rounds> [std|C]
    f = modal.Function.from_name("tabr-n1b", "run_full")
    c = f.spawn(CFG, sys.argv[2], int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "std"); print("spawned full", c.object_id)

if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "launch":
    mode = sys.argv[2]; c_rule = sys.argv[3] if len(sys.argv) > 3 else "B"
    f = modal.Function.from_name("tabr-n1b", "run")
    c = f.spawn(CFG, mode, c_rule); print("spawned", mode, c_rule, c.object_id)
