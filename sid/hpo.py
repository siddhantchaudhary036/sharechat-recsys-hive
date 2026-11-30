"""XGB hyper-parameter search on a 150K-row sample (multi-fidelity), Modal modal-acct-b, ONE L4 at a time.
  python sid/hpo.py transfer        do settings ranked on 150K rows keep their rank on full rows? (K3, champion + 8 random)
  python sid/hpo.py optuna [n]      TPE on the sample, K3+V2, objective = mean fold AUC (champion enqueued as trial 0)
  python sid/hpo.py report <name>
Phase budget $2 (out/sid/hpo_state.json)."""
import os, sys, json, time, subprocess
os.environ["MODAL_PROFILE"] = "modal-acct-b"; os.environ["MODAL_IMAGE_BUILDER_VERSION"] = "2025.06"   # BEFORE import modal
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, modal
import blend_lab as B

STATE = B.ROOT / "out/sid/hpo_state.json"; BUDGET = 2.0
XGB = B.STEPS["s2"]["x_pca"]          # current XGB champion (1771ead8, 4-fold 0.83998)
CFG = {k: XGB[k] for k in ("blocks", "drop", "params")}

def load_state(): return json.loads(STATE.read_text()) if STATE.exists() else {"spend": []}
def spent(st): return sum(x["usd"] for x in st["spend"])

def deploy():
    r = subprocess.run([sys.executable, "-m", "modal", "deploy", "sid_xgb_modal.py"], cwd=B.ROOT / "sid", env=os.environ,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(r.stdout[-150:], r.stderr[-400:]); assert r.returncode == 0

def launch(job):
    st = load_state()
    if spent(st) > BUDGET - 0.3: print(f"BUDGET STOP ${spent(st):.2f} / ${BUDGET}"); return None
    if not B.workspace_idle(): sys.exit(1)
    deploy()
    print(f"{time.strftime('%H:%M:%S')} ONE L4 container: hpo {job['mode']} {job['name']} folds {job['folds']}", flush=True)
    t0 = time.time(); res = modal.Function.from_name("sid-xgb", "hpo_xgb").spawn(job).get(timeout=8 * 3600)
    res["minutes"] = (time.time() - t0) / 60        # wall clock: retried containers reset the in-function timer
    usd = res["minutes"] / 60 * B.RATE_GPU; st["spend"].append({"what": job["name"], "usd": usd}); STATE.write_text(json.dumps(st, indent=1))
    print(f"container {res['minutes']:.1f} min ≈ ${usd:.2f}; phase spend ${spent(st):.2f} / ${BUDGET}")
    return res

def report(name):
    from scipy.stats import spearmanr
    res = B.vj(f"results/hpo/{name}.json")
    if res.get("rows"):
        rows = sorted(res["rows"], key=lambda r: -r["auc_full"])
        print(f"{'cand':9s} {'AUC 150K':>9s} {'AUC full':>9s}  iters(sub/full)  params (sample scale)")
        for r in rows:
            p = ", ".join(f"{k}={v:.3g}" for k, v in r["params"].items())
            print(f"{r['cand']:9s} {r['auc_sub']:.5f}  {r['auc_full']:.5f}  {r['iters_sub']:5d}/{r['iters_full']:<5d}  {p}")
        a = [r["auc_sub"] for r in rows]; b = [r["auc_full"] for r in rows]
        print(f"Spearman(sample rank, full rank) = {spearmanr(a, b)[0]:.2f}; full-AUC spread {max(b) - min(b):.5f}; "
              f"champion full rank {1 + [r['cand'] for r in rows].index('champion')} / {len(rows)}")
        top = max(rows, key=lambda r: r["auc_sub"]); print(f"sample's #1 = {top['cand']} -> full rank {1 + rows.index(top)}")
    if res.get("trials"):
        tr = sorted(res["trials"], key=lambda t: -t["value"]); base = [t for t in res["trials"] if t["number"] == 0][0]   # trial 0 = champion
        print(f"{len(tr)} trials; champion (trial 0) {base['value']:.5f}; best {tr[0]['value']:.5f} (+{tr[0]['value'] - base['value']:.5f})")
        for t in tr[:5]:
            print(f"  #{t['number']:2d} {t['value']:.5f} {t.get('fold_auc', t.get('prior'))}  " + ", ".join(f"{k}={v:.3g}" for k, v in t["params"].items()))

SCALED = ("min_child_weight", "reg_lambda", "reg_alpha", "gamma")
def tuned_cfg(study="xgb_tpe_full_v1", rank=0):
    """rank-th best trial -> absolute params at K3 full scale (ratio K3 fit rows / 150K), lr .05, 2 seeds (= champion protocol)."""
    tr = sorted(B.vj(f"results/hpo/{study}.json")["trials"], key=lambda t: -t["value"])[rank]
    r = 1_000_000 / 150_000
    p = {k: (v * r if k in SCALED else v) for k, v in tr["params"].items()}
    c = dict(XGB); c["params"] = {**XGB["params"], **p}; c["seeds"] = [0, 1]
    return c, tr

def confirm(folds, rank=0):
    st = load_state()
    if spent(st) > BUDGET - 0.25: print(f"BUDGET STOP ${spent(st):.2f} / ${BUDGET}"); return
    c, tr = tuned_cfg(rank=rank); h = B.key(c)
    print(f"trial #{tr['number']} (K3 lr.1 {tr['value']:.5f}) -> cfg {h}: {c['params']}")
    by_fold = {f: [dict(c, name=f"{h}__{f}", wave="CV", scheme=f)] for f in folds}
    if not B.workspace_idle(): sys.exit(1)
    print(f"{time.strftime('%H:%M:%S')} ONE L4 container: confirm {h} folds {folds}", flush=True)
    t0 = time.time(); res = modal.Function.from_name("sid-xgb", "train_cv").spawn(folds, by_fold).get(timeout=8 * 3600)
    res["total_min"] = (time.time() - t0) / 60
    usd = res["total_min"] / 60 * B.RATE_GPU; st["spend"].append({"what": f"confirm {h} {folds}", "usd": usd}); STATE.write_text(json.dumps(st, indent=1))
    print(f"container {res['total_min']:.1f} min ≈ ${usd:.2f}; phase spend ${spent(st):.2f} / ${BUDGET}")
    ref = {f: B.vj(f"results/CV/{B.key(XGB)}__{f}.json")["auc"] for f in folds}
    new = {f: B.vj(f"results/CV/{h}__{f}.json") for f in folds}
    d = np.array([new[f]["auc"] - ref[f] for f in folds])
    for f in folds: print(f"  {f} champion {ref[f]:.5f}  tuned {new[f]['auc']:.5f}  Δ {new[f]['auc'] - ref[f]:+.5f}  iters {new[f]['best_iters']}")
    print(f"tuned XGB Δ vs champion {d.mean():+.5f}, up {(d > 0).sum()}/{len(folds)}")

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "transfer":
        if launch(dict(mode="transfer", name="xgb_transfer_v1", cfg=CFG, lr=0.1, folds=["K3"], n_sub=150_000, n_random=8)): report("xgb_transfer_v1")
    elif cmd == "optuna":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
        if launch(dict(mode="optuna", name="xgb_tpe_v1", cfg=CFG, lr=0.1, folds=["K3", "V2"], n_sub=150_000, n_trials=n, timeout_s=2700)): report("xgb_tpe_v1")
    elif cmd == "optuna_full":     # TPE on ALL K3 fit rows (transfer test was only borderline: Spearman 0.55), warm-started
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 20  # with the 9 transfer settings (same objective: K3 full, lr .1, seed 0)
        tr = B.vj("results/hpo/xgb_transfer_v1.json")["rows"]; tr = sorted(tr, key=lambda r: r["cand"] != "champion")
        fill = {"colsample_bynode": 1.0, "reg_alpha": 1e-3, "gamma": 1e-3}
        prior = [dict(label=r["cand"], value=r["auc_full"], params={**fill, **r["params"]}) for r in tr]
        if launch(dict(mode="optuna", full=True, name="xgb_tpe_full_v1", cfg=CFG, lr=0.1, folds=["K3"], n_sub=150_000,
                       n_trials=len(prior) + n, timeout_s=2700, prior=prior)): report("xgb_tpe_full_v1")
    elif cmd == "confirm": confirm(sys.argv[2].split(","), int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    elif cmd == "report": report(sys.argv[2])
