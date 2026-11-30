"""RealMLP full-train refit + test predictions on Modal modal-acct-c (ONE GPU job; waits for a running container to finish).
Recipe = v2_r2_ep24 (V2 0.83988): n_ens 4, no label smoothing, batch 1024, 24-epoch lr schedule stopped at epoch 21
(its best V2 epoch), all 1,537,638 train rows with FULL-scheme features, predict all 1,037,090 test rows.
Prereq: data on modal-acct-c volume realmlp-sharechat /full/ (work/realmlp/prep_full.py, then `python work/realmlp/full_refit.py upload`).
  python work/realmlp/full_refit.py upload   copy out/realmlp/full/* to modal-acct-c /full/ (no GPU)
  python work/realmlp/full_refit.py smoke    GPU check: 40k train rows, 2 epochs (~$0.05)
  python work/realmlp/full_refit.py run      the refit (~35-40 min on a T4, ~$0.8) -> out/realmlp/test/realmlp_full.csv
CSV = id,watched in sample_submission id order (verified: same ids, same count, no NaN, values in (0,1))."""
import os, sys, json, time, subprocess
os.environ["MODAL_PROFILE"] = "modal-acct-c"; os.environ["PYTHONIOENCODING"] = "utf-8"; os.environ["MSYS_NO_PATHCONV"] = "1"
os.environ["MODAL_IMAGE_BUILDER_VERSION"] = "2025.06"
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np, modal

ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).parent
CFG = {"name": "full_r2_ep24_stop21", "seed": 0, "stop_epoch": 21, "params": {"n_epochs": 24, "n_ens": 4, "use_ls": False}}
RATE = 0.80 + 4 * 0.047 + 64 * 0.008


def sh(*a):
    r = subprocess.run(list(a), capture_output=True, text=True, encoding="utf-8", errors="replace", env=os.environ)
    print((r.stdout + r.stderr)[-600:]); return r


def busy():
    r = subprocess.run(["modal", "container", "list", "--json"], capture_output=True, text=True, encoding="utf-8", env=os.environ)
    return len(json.loads(r.stdout or "[]"))


def upload():
    for f in ["meta.json", "y.npy", "te_id.npy", "C_tr.npy", "C_te.npy", "X_te.npy", "X_tr.npy"]:
        t = time.time(); sh("modal", "volume", "put", "--force", "realmlp-sharechat", str(ROOT / "out/realmlp/full" / f), f"/full/{f}")
        print(f"  {f} {time.time() - t:.0f}s", flush=True)
    sh("modal", "volume", "ls", "realmlp-sharechat", "/full")


def launch(smoke):
    t0 = time.time()
    while busy():
        if time.time() - t0 > 3600: print("modal-acct-c busy for 60 min, not launching"); sys.exit(1)
        time.sleep(20)
    r = subprocess.run([sys.executable, "-m", "modal", "deploy", "realmlp_modal.py"], cwd=HERE, env=os.environ,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(r.stdout[-200:], r.stderr[-600:]); assert r.returncode == 0
    cfg = dict(CFG, name=CFG["name"] + ("_smoke" if smoke else ""), params=dict(CFG["params"], n_epochs=2) if smoke else CFG["params"],
               stop_epoch=2 if smoke else CFG["stop_epoch"])
    t = time.time(); print(time.strftime("%H:%M:%S"), "refit", cfg, flush=True)
    res = modal.Function.from_name("realmlp", "refit").spawn(cfg, 40_000 if smoke else 0).get(timeout=3 * 3600)
    mins = (time.time() - t) / 60
    sp_path = ROOT / "out/realmlp/spend.json"; sp = json.loads(sp_path.read_text()) if sp_path.exists() else []
    sp.append({"what": cfg["name"], "minutes": round(mins, 2), "usd": round(mins / 60 * RATE, 3)}); sp_path.write_text(json.dumps(sp, indent=1))
    print(json.dumps(res, default=str)[:1500]); print(f"call {mins:.1f} min ≈ ${mins / 60 * RATE:.2f}")
    if res.get("status") != "ok" or smoke:
        return
    d = ROOT / "out/realmlp/test"; d.mkdir(parents=True, exist_ok=True)
    sh("modal", "volume", "get", "--force", "realmlp-sharechat", f"/full/{cfg['name']}/te_pred.npy", str(d / "te_pred.npy"))
    sh("modal", "volume", "get", "--force", "realmlp-sharechat", f"/full/{cfg['name']}/result.json", str(d / "result.json"))
    write_csv(d / "te_pred.npy", d / "realmlp_full.csv")


def write_csv(pred_path, out_path):
    import pandas as pd
    p = np.load(pred_path); ids = np.load(ROOT / "out/realmlp/full/te_id.npy", allow_pickle=True)
    ss = pd.read_csv(ROOT / "data/sharechat/sample_submission.csv")
    assert len(p) == len(ids) == len(ss), (len(p), len(ids), len(ss))
    s = pd.Series(p, index=pd.Index(ids).astype(ss["id"].dtype))
    assert s.index.is_unique and set(s.index) == set(ss["id"]), "test ids do not match sample_submission"
    sub = pd.DataFrame({"id": ss["id"], "watched": s.loc[ss["id"]].to_numpy()})
    assert sub["watched"].notna().all() and ((sub["watched"] > 0) & (sub["watched"] < 1)).all()
    sub.to_csv(out_path, index=False)
    import hashlib
    print(f"wrote {out_path} rows {len(sub)} mean {sub['watched'].mean():.4f} sha256 {hashlib.sha256(open(out_path, 'rb').read()).hexdigest()[:16]}")


if __name__ == "__main__":
    {"upload": upload, "smoke": lambda: launch(True), "run": lambda: launch(False)}[sys.argv[1]]()
