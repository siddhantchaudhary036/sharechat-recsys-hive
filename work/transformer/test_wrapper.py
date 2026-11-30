"""End-to-end CPU test of the Modal job wrapper (tf_modal._run_jobs -> _train / _final) on a local fake volume, so a
bug in result writing, blends, skip/resume, early kill or the final CSV costs nothing instead of a GPU job.
Builds <scratch>/vol from smoke_cpu.py's mini cache (run that first) + a fake test part + fake XGB/TabM refs.
Usage (from work/transformer/):  python test_wrapper.py <smoke_scratch_dir> <scratch_dir>
"""
import os, sys, json, shutil, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SMK, SCR = sys.argv[1], sys.argv[2]
VOLD = f"{SCR}/vol"


def build():
    if os.path.isdir(VOLD):
        shutil.rmtree(VOLD)
    shutil.copytree(f"{SMK}/cache", f"{VOLD}/cache"); shutil.copytree(f"{SMK}/nn/cache", f"{VOLD}/nn/cache")
    m = json.load(open(f"{VOLD}/cache/meta.json")); n_te = 3000
    for a in ("num", "emb", "embnull"):                   # fake test part: the first rows of train, re-labelled te
        np.save(f"{VOLD}/cache/te_{a}.npy", np.load(f"{VOLD}/cache/tr_{a}.npy")[:n_te])
    np.save(f"{VOLD}/cache/te_codes.npy", np.load(f"{VOLD}/cache/tr_codes.npy")[:n_te])
    np.save(f"{VOLD}/nn/cache/te_time.npy", np.load(f"{VOLD}/nn/cache/tr_time.npy")[:n_te])
    np.save(f"{VOLD}/cache/te_id.npy", np.array([f"id{i}" for i in range(n_te)], dtype=object))
    m["n_te"] = n_te; json.dump(m, open(f"{VOLD}/cache/meta.json", "w"))
    return m["n_tr"]


class FakeVol:
    commits = 0
    def commit(self): FakeVol.commits += 1
    def reload(self): pass


def main():
    t0 = time.time(); N = build()
    import tf_data, tf_modal
    F = int(N * 0.7); tf_data.SCHEMES["SMK"] = F
    tf_data.V = VOLD; tf_data.OUT = f"{VOLD}/nn"
    tf_modal.V = VOLD; tf_modal.TF = f"{VOLD}/tf"; tf_modal.vol = FakeVol()
    y = np.load(f"{VOLD}/cache/y.npy"); yv = y[F:]
    rng = np.random.default_rng(1)
    for pth, noise in [(tf_data.XGB_REF, 0.8), (tf_modal.TABM_REF, 0.6)]:   # fake refs: label + noise, right length
        fp = f"{VOLD}/{pth.format(fold='SMK')}"; os.makedirs(os.path.dirname(fp), exist_ok=True)
        np.save(fp, (1 / (1 + np.exp(-(yv * 2 - 1 + rng.normal(0, 1 / noise, len(yv)))))).astype(np.float32))
    tiny = dict(d=16, layers=1, heads=2, ff=32, head_hidden=16, proj_dim=8, batch=1024, warmup=10, warmup_ft=5,
                epochs_joint=2, epochs_ft=1, epochs_sup=3, patience_joint=5, patience_ft=5, patience_sup=5,
                attn_dropout=False, wave="TW", fold="SMK")
    jobs = [dict(fn="train_fold", cfg=dict(tiny, name="ssl", seeds=[0, 1])),
            dict(fn="train_fold", cfg=dict(tiny, name="sup_floor", ssl=False, floor=[[2, 0.99]], seeds=[0, 1])),
            dict(fn="train_fold", cfg=dict(tiny, name="sup_ref", ssl=False, kill_ref={"sup@1": 0.99, "sup@2": 0.99},
                                           kill_after=2)),
            dict(fn="final_fit", cfg=dict(tiny, name="fin", ssl=False, final_sup=2, final_snap=2, seeds=[0, 1]))]
    # CPU prep cache (prep_cache body): SMK train part + FULL test part cached; FULL train part computed in-container
    from tf_train import DEFAULT
    dirs = tf_modal._prep_cache([dict(F=F, part="tr"), dict(F=None, part="te")])
    Dc = tf_modal._prepare_or_load(F, DEFAULT, "tr"); Df = tf_data._prepare(F, DEFAULT, "tr")
    for k in tf_modal.PREP_ARRAYS + ("names", "card", "cat_cols"):
        assert np.array_equal(np.asarray(Dc[k]), np.asarray(Df[k]), equal_nan=k in ("X", "edges")), k
    print("prep cache identical to a fresh _prepare:", dirs)
    out = tf_modal._run_jobs(jobs)
    print(json.dumps(out, indent=1, default=str))
    assert all(o["status"] == "ok" for o in out), out
    R = {n: json.load(open(f"{VOLD}/tf/results/TW/{n}__SMK.json")) for n in ("ssl", "sup_floor", "sup_ref")}
    b = R["ssl"]["blend"]
    assert set(b) == {"xgb", "tabm", "three_way"} and len(R["ssl"]["auc_seeds"]) == 2, b.keys()
    assert R["ssl"]["auc_snap"] is not None and "blend_snap" in R["ssl"], R["ssl"].get("auc_snap")
    assert os.path.exists(f"{VOLD}/tf/results/TW/ssl__SMK_snap_va.npy")
    print("ssl: snapshot-average auc", round(R["ssl"]["auc_snap"], 4), "vs best epoch", round(R["ssl"]["auc"], 4), R["ssl"]["snap_best"])
    print("ssl: auc", round(R["ssl"]["auc"], 4), "3-way delta", round(b["three_way"]["best_delta_vs_tabm_xgb"], 5),
          "@", b["three_way"]["best"])
    k = R["sup_floor"]
    assert k["killed"][0] and len(k["runs"]) == 1 and len(k["runs"][0]["hist"]) == 2, (k["killed"], k["runs"][0]["hist"])
    k = R["sup_ref"]
    assert k["killed"][0] and len(k["runs"][0]["hist"]) == 2, k["killed"]
    fin = json.load(open(f"{VOLD}/tf/sub/fin.json"))
    import pandas as pd
    sub = pd.read_csv(f"{VOLD}/tf/sub/fin.csv")
    assert len(sub) == 3000 and list(sub.columns) == ["id", "watched"] and fin["seed_corr"] is not None
    assert all(r["final_snap_epochs"] == [f"s{r['seed']}_ep1_test.npy", f"s{r['seed']}_ep2_test.npy"] for r in fin["runs"]), fin["runs"][0].get("final_snap_epochs")
    assert len(os.listdir(f"{VOLD}/tf/ckpt/TW/ssl__SMK/" + os.listdir(f"{VOLD}/tf/ckpt/TW/ssl__SMK")[0])) == 6  # 2x done+pred+snap, no .pt
    print("first pass OK; reusing-prep and floor/kill_ref kills verified; commits", FakeVol.commits)
    # second pass: every job must be skipped from its result file (idempotent relaunch after a retry / preemption)
    t1 = time.time(); out2 = tf_modal._run_jobs(jobs)
    assert [o["auc"] for o in out2] == [o["auc"] for o in out] and time.time() - t1 < 30, out2
    print(f"second pass skipped all jobs in {time.time()-t1:.1f}s | WRAPPER TEST OK in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
