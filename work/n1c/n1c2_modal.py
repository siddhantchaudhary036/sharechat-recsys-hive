"""N1 arm C (Claude Code, 25 Nov ~22:45): decouple N1b's two mechanisms.

Theory (LOG 22:10 N2 + N1b A/B): N1b's video-space neighbour means of ITEM-STATIC columns are near-copies of the row's own
column (81% of video neighbours are the same item). They do two things: (1) raise the column's chance to be sampled under
colsample_bytree 0.5 (the N2 effect), (2) stop being copies when the item's own past rows leave the bank (stale bank at
test horizons) -> arm A's decay. Arm C keeps (1) with a bank-free tool (feature_weights 3x on own feature54) and removes
(2) by dropping the copy columns. What remains is the genuine neighbour signal (user-space means, video-space audience
means, similarities).
Copy rule (data-driven, fixed before training): video-space column n1_video_k10_<c> whose Pearson corr with own <c> on fit
rows (rule A bank, 300k-row sample, rng 0) is >= 0.90 -> drop n1_video_k10_<c> and n1_video_k100_<c>.
Arms: CA (rule A features), CB (rule B features); sid 1771ead8 V2 recipe, ES on V2, seeds 0 / 1, one container per run.
Pseudo-horizon: valid rows rebuilt with the bank cut at fit_end - L (saved ph_L*_{user,video}.npy), fixed boosters.
Outputs /vol/tabr2/n1c/V2/{arm}_s{seed}{.json,_va.npy,.ubj,_ph_L*.npy} on krishna sid-sharechat.
Deploy: MODAL_IMAGE_BUILDER_VERSION=2025.06 MODAL_PROFILE=modal-acct-k modal deploy work/n1c/n1c_modal.py
Launch: MODAL_PROFILE=modal-acct-k python work/n1c/n1c_modal.py launch CA,CB
"""
import json, os, sys, time
import modal

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "sid"), os.path.join(ROOT, "work", "tabr")]
app = modal.App("n1c2")
vol = modal.Volume.from_name("sid-sharechat"); tfvol = modal.Volume.from_name("tf-sharechat")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("xgboost==3.0.3", "numpy==2.2.6", "pandas==2.2.3", "pyarrow==19.0.1", "scikit-learn==1.6.1",
                      "optuna==4.2.1", "catboost==1.2.8")
         .add_local_python_source("sid_xgb_modal"))
V = "/vol"; SRC = f"{V}/tabr2/n1b/V2"; OUT = f"{V}/tabr2/n1c/V2"
_cfgp = os.path.join(ROOT, "work", "tabr", "n1_base_cfg.json"); CFG = json.load(open(_cfgp)) if os.path.exists(_cfgp) else None
KS = (10, 100); TOP_N = 30
GROW6 = ["feature416", "feature417", "feature428", "feature429", "feature430", "feature418"]
FW = {"feature54": 3.0}; COPY_R = 0.90


def col_names(space, cols):
    nm = []
    for k in KS:
        nm += [f"n1_{space}_k{k}_{c}" for c in cols] + [f"n1_{space}_k{k}_sim"]
    return nm


def _link_work(work="/work"):
    src_cache = "/tf/cache" if os.path.isdir("/tf/cache") else f"{V}/cache"
    os.makedirs(f"{work}/cache", exist_ok=True)
    for f in os.listdir(src_cache):
        if not os.path.exists(f"{work}/cache/{f}"): os.symlink(f"{src_cache}/{f}", f"{work}/cache/{f}")
    for d in ("feat", "results"):
        if not os.path.exists(f"{work}/{d}"): os.symlink(f"{V}/{d}", f"{work}/{d}")
    return work


@app.function(image=image, gpu="H100", volumes={V: vol, "/tf": tfvol}, cpu=8, memory=49152, timeout=2 * 3600,
              max_containers=8, retries=modal.Retries(max_retries=2, initial_delay=5.0))
def run(cfg: dict, arm: str, seed: int):
    import numpy as np, xgboost as xgb
    import sid_xgb_modal as S
    from sklearn.metrics import roc_auc_score
    vol.reload(); S.V = _link_work(); os.makedirs(OUT, exist_ok=True); t0 = time.time(); tag = f"{arm}_s{seed}"
    rule = {"CA": "A", "CB": "B", "X0": None, "X54": None, "AF": "A", "CA2": "A", "CB2": "B", "X2": None}[arm]
    fwm = {**FW, **({"latent_u4_v6": 3.0} if arm.endswith("2") else {})}   # *2 arms: also upweight the 2nd starved feature   # X0 / X54: plain / fw54 seed check; AF = A + fw54, copies KEPT
    D = S._prepare(cfg); params = S._base_params(cfg); F, va = D["F"], D["va"]
    gain = list(json.load(open(f"{V}/results/CV/1771ead8__V2.json"))["top_gain"])
    top = [n for n in gain if n in D["names"]][:TOP_N]
    cols_all = top + [g for g in GROW6 if g in D["names"] and g not in top]
    all_names = {s: col_names(s, cols_all) for s in ("user", "video")}; std = {s: col_names(s, top) for s in ("user", "video")}
    # copy rule, fixed from rule A fit rows (same set for both arms)
    vA = np.load(f"{SRC}/ruleA_video.npy", mmap_mode="r")
    smp = np.sort(np.random.default_rng(0).choice(F, 300_000, replace=False)); corrs = {}
    for c in top:
        own = D["X"][smp, D["names"].index(c)].astype(np.float64); nb = np.asarray(vA[smp, all_names["video"].index(f"n1_video_k10_{c}")], np.float64)
        ok = np.isfinite(own) & np.isfinite(nb)
        corrs[c] = float(np.corrcoef(own[ok], nb[ok])[0, 1]) if ok.sum() > 1000 and own[ok].std() > 0 else 0.0
    copies = [c for c in top if corrs[c] >= COPY_R]
    drop = {f"n1_video_k{k}_{c}" for c in copies for k in KS}
    keep = {s: [n for n in std[s] if n not in drop] for s in ("user", "video")}
    if rule is None:
        keep = {"user": [], "video": []}
    if arm == "AF":
        keep = {s: list(std[s]) for s in ("user", "video")}
    print("copies", copies, "kept", {s: len(v) for s, v in keep.items()}, flush=True)

    def add_cols(mats, rows=None):
        out = []
        for s in ("user", "video"):
            M = mats[s]; idx = [all_names[s].index(n) for n in keep[s]]
            out.append(np.asarray(M[:, idx] if rows is None else M[rows][:, idx], np.float32))
        return out
    mats = {s: np.load(f"{SRC}/rule{rule or 'A'}_{s}.npy", mmap_mode="r") for s in ("user", "video")}
    names = list(D["names"]) + keep["user"] + keep["video"]; cats = list(D["cats"]) + [False] * (len(keep["user"]) + len(keep["video"]))
    Da = dict(D); Da["X"] = np.hstack([D["X"]] + add_cols(mats)); Da["names"] = names; Da["cats"] = cats
    dtr, dva = S._dmats(Da, cfg, params)
    if arm != "X0":
        fw = np.ones(len(names), np.float32)
        for c, w in fwm.items(): fw[names.index(c)] = w
        dtr.set_info(feature_weights=fw)
    r, pv, b = S._fit_one(Da, cfg, params, dtr, dva, seed)
    np.save(f"{OUT}/{tag}_va.npy", pv.astype(np.float32)); b.save_model(f"{OUT}/{tag}.ubj"); vol.commit()
    g = b.get_score(importance_type="total_gain"); tot = sum(g.values()) or 1
    res = dict(arm=arm, rule=rule, seed=seed, auc=r["auc"], best_iter=r["best_iter"], n_feat=len(names), copies=copies,
               corrs=corrs, n1_gain=float(sum(v for k, v in g.items() if k.startswith("n1")) / tot),
               f54_gain=float(g.get("feature54", 0) / tot), top_n1=sorted(((v / tot, k) for k, v in g.items() if k.startswith("n1")), reverse=True)[:10])
    # pseudo-horizon: valid rows with stale banks (fixed booster)
    ft = ["c" if c else "q" for c in cats]; Xva = D["X"][va]
    for key in ("L0", "L12", "L24", "L36"):
        pm = {s: np.load(f"{SRC}/ph_{key}_{s}.npy", mmap_mode="r") for s in ("user", "video")}
        dm = xgb.DMatrix(np.hstack([Xva] + add_cols(pm)), feature_names=names, feature_types=ft, enable_categorical=True)
        p = b.predict(dm, iteration_range=(0, r["best_iter"]))
        np.save(f"{OUT}/{tag}_ph_{key}.npy", p.astype(np.float32)); res[f"ph_{key}"] = float(roc_auc_score(D["y"][va], p))
        if key == "L0": res["L0_maxdiff_vs_va"] = float(np.abs(p - pv).max())
    res["minutes"] = (time.time() - t0) / 60
    json.dump(res, open(f"{OUT}/{tag}.json", "w"), default=float); vol.commit(); print(res, flush=True); return res


@app.function(image=image, gpu="H100", volumes={V: vol, "/tf": tfvol}, cpu=8, memory=49152, timeout=2 * 3600,
              max_containers=2, retries=modal.Retries(max_retries=2, initial_delay=5.0))
def run_final(cfg: dict, arm: str, rounds: int, copies: list, seeds: list = (0, 1)):
    """Arm C FULL fit: all train rows; neighbour features reused from the N1b full fits' cached kNN matrices
    (/vol/tabr2/n1b/FULL_{rule}_std/tr_{rule}_std_*.npy, te_std_*.npy; train rows = rule A / B, test rows = serving rule),
    minus the copy columns fixed on V2, + feature_weights 3x on feature54; fixed rounds; boosters + per-seed test preds
    + n1c.csv under /vol/tabr2/n1c/FULL_{arm}/. Resumes per seed."""
    import numpy as np, pandas as pd, xgboost as xgb
    import sid_xgb_modal as S
    vol.reload(); work = _link_work(); S.V = work; rule = {"CA": "A", "CB": "B", "CA2": "A", "CB2": "B"}[arm]; t0 = time.time()
    fwm = {**FW, **({"latent_u4_v6": 3.0} if arm.endswith("2") else {})}
    out = f"{V}/tabr2/n1c/FULL_{arm}"; os.makedirs(out, exist_ok=True); src = f"{V}/tabr2/n1b/FULL_{rule}_std"
    X, names, cats = S._load_matrix("FULL", cfg["blocks"], cfg.get("drop"), "tr")
    Xt, names_t, _ = S._load_matrix("FULL", cfg["blocks"], cfg.get("drop"), "te"); assert names_t == names
    y = np.load(f"{work}/cache/y.npy").astype(np.float32); ids = np.load(f"{work}/cache/te_id.npy", allow_pickle=True)
    gain = list(json.load(open(f"{V}/results/CV/1771ead8__V2.json"))["top_gain"])
    top = [n for n in gain if n in names][:TOP_N]; std = {s: col_names(s, top) for s in ("user", "video")}
    drop = {f"n1_video_k{k}_{c}" for c in copies for k in KS}
    keep = {s: [n for n in std[s] if n not in drop] for s in ("user", "video")}
    add_tr, add_te, add_names = [], [], []
    for s in ("user", "video"):
        mtr = np.load(f"{src}/tr_{rule}_std_{s}.npy", mmap_mode="r"); mte = np.load(f"{src}/te_std_{s}.npy", mmap_mode="r")
        assert mtr.shape == (len(y), len(std[s])) and mte.shape == (len(ids), len(std[s])), (s, mtr.shape, mte.shape)
        idx = [std[s].index(n) for n in keep[s]]
        add_tr.append(np.asarray(mtr[:, idx], np.float32)); add_te.append(np.asarray(mte[:, idx], np.float32)); add_names += keep[s]
    params = S._base_params(cfg); names2 = list(names) + add_names
    ft = ["c" if c else "q" for c in list(cats) + [False] * len(add_names)]
    dtr = xgb.QuantileDMatrix(np.hstack([X] + add_tr), label=y, feature_names=names2, feature_types=ft, enable_categorical=True,
                              max_bin=params["max_bin"]); del X, add_tr
    fw = np.ones(len(names2), np.float32)
    for c, w in fwm.items(): fw[names2.index(c)] = w
    dtr.set_info(feature_weights=fw)
    dte = xgb.QuantileDMatrix(np.hstack([Xt] + add_te), ref=dtr, feature_names=names2, feature_types=ft, enable_categorical=True); del Xt, add_te
    preds = []
    for sd in seeds:
        done = f"{out}/n1c_s{sd}_test.npy"
        if os.path.exists(done):
            preds.append(np.load(done)); continue
        b = xgb.train({**params, "seed": sd}, dtr, rounds); p = b.predict(dte)
        b.save_model(f"{out}/n1c_s{sd}.ubj"); np.save(done, p.astype(np.float32)); preds.append(p); vol.commit()
        print(time.strftime("%H:%M:%S"), arm, "seed", sd, "done", flush=True)
    pm = np.mean(preds, 0).astype(np.float64)
    assert len(ids) == len(pm) == 1_037_090 and np.isfinite(pm).all() and ((pm >= 0) & (pm <= 1)).all()
    pd.DataFrame({"id": ids, "watched": pm}).to_csv(f"{out}/n1c.csv", index=False)
    res = dict(arm=arm, rounds=rounds, copies=copies, n_feat=len(names2), rows=int(len(pm)), mean=float(pm.mean()),
               seed_corr=float(np.corrcoef(preds)[0, 1]) if len(preds) > 1 else None, minutes=(time.time() - t0) / 60)
    json.dump(res, open(f"{out}/n1c_full.json", "w")); vol.commit(); print(res, flush=True); return res


if __name__ == "__main__" and len(sys.argv) > 4 and sys.argv[1] == "final":   # python n1c_modal.py final <CA|CB> <rounds> <copy1,copy2,..>
    f = modal.Function.from_name("n1c2", "run_final")
    c = f.spawn(CFG, sys.argv[2], int(sys.argv[3]), sys.argv[4].split(",")); print("spawned final", sys.argv[2], c.object_id)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "launch":
    f = modal.Function.from_name("n1c2", "run")
    seeds = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else (0, 1)
    for arm in sys.argv[2].split(","):
        for s in seeds:
            c = f.spawn(CFG, arm, s); print("spawned", arm, s, c.object_id)

