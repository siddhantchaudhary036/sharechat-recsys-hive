"""Drift-pruned twins of Arsen's GBDT legs (his v1 + v2 scripts UNCHANGED; MIT, others/arsen123/).

For each leg: <leg>_pr (cache built by prune_features.py --drop drift137: 102 raw drift cols removed before his feature
engineering + the 35 dot_ drift cols after it) and <leg>_un (same script, same seed, --drop none = his cache as published),
on the same container/GPU, fit [0, 1.15M) = our V2 cut, early stopping on V2 (his own protocol). Test predictions come
from the V2-fit model (test_pred.py) -> <name>_valtest.npy. No refit unless full=True (Siddhant's OK only): then his own
--full step runs, with rounds = V2 best rounds x 1.155.

Data: raw parquet uploaded to chow ts-sharechat:/arsen_raw as 500 MB byte parts (reassembled + sha256-checked here).
Outputs: ts-sharechat:/arsen_prune/<name>/{models,artifacts,predictions}, committed per step; reruns skip finished steps.

  (PowerShell, from work/arsen_prune/) $env:MODAL_PROFILE='modal-acct-c'; $env:MODAL_IMAGE_BUILDER_VERSION='2025.06'
  modal deploy arsen_prune_modal.py
  python -c "import modal; modal.Function.from_name('arsen-prune','run_all').spawn()"                  # V2 twins
  python -c "import modal; modal.Function.from_name('arsen-prune','run_all').spawn(full=True, only=['corrected_d5_pr'])"  # refit
"""
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
import modal

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else None
app = modal.App("arsen-prune")
vol = modal.Volume.from_name("ts-sharechat")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("numpy==1.26.4", "pandas==2.2.3", "pyarrow==19.0.1", "xgboost==2.1.4", "scikit-learn==1.6.1",
                      "catboost==1.2.8", "lightgbm==4.6.0", "scipy==1.15.2"))
if ROOT is not None:
    image = (image.add_local_dir(str(ROOT / "others/arsen123/row-local-modules"), "/arsen1")
             .add_local_dir(str(ROOT / "others/arsen123/modules-v2-20261124/extracted"), "/arsen2")
             .add_local_file(str(_HERE.parent / "prune_features.py"), "/prune/prune_features.py")
             .add_local_file(str(_HERE.parent / "test_pred.py"), "/prune/test_pred.py"))

V2_CUT = "2026-10-28 04:47:06.843"
SHA = {"train": "b3a7b0bede820200f9018421d4bfdd8dcafabd8874d8208623ab7dee3295b953",
       "test": "645960fec597d6d18330b2d7862b913636feb194a448fb2e19dcc225fca4a6e4"}
# (leg, script dir, script, his args (from arsen_v1_modal.py / arsen_modal.py), model kind)
LEGS = [("corrected_d5", 1, "train.py", ["--block", "rich", "--depth", "5", "--lr", ".03", "--rounds", "1800", "--nodate"], "xgb"),
        ("corrected_d8", 1, "train.py", ["--block", "rich", "--depth", "8", "--lr", ".025", "--rounds", "1500", "--nodate", "--colsample", ".45"], "xgb"),
        ("d3_101", 2, "train.py", ["--block", "rich", "--nodate", "--depth", "3", "--lr", ".025", "--colsample", ".8", "--mcw", "20", "--seed", "101", "--rounds", "3500"], "xgb"),
        ("corrected_cat", 1, "cat_train.py", ["--block", "rich", "--depth", "7", "--lr", ".04"], "cat"),
        ("lgb31ord", 2, "train_lgb.py", ["--leaves", "31", "--ordinal"], "lgb")]
EXT = {"xgb": "ubj", "lgb": "txt", "cat": "cbm"}


def sh(cmd, log):
    print("===", " ".join(cmd), flush=True)
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout: print(line, end="", flush=True); f.write(line); f.flush()
        rc = p.wait()
    if rc != 0: raise RuntimeError(f"{cmd} rc={rc}")


@app.function(image=image, gpu=["L40S", "A10G", "L4"], cpu=8, memory=98304, timeout=4 * 3600,
              volumes={"/vol": vol}, retries=modal.Retries(max_retries=1, initial_delay=10.0))
def run_all(full: bool = False, only: list = None, variants: list = None):
    vol.reload(); state = Path("/vol/arsen_prune"); (state / "logs").mkdir(parents=True, exist_ok=True)
    variants = variants or ["pr", "un"]
    plan = [(leg + "_" + v, v, d, s, a, k) for leg, d, s, a, k in LEGS for v in variants]
    if only: plan = [p for p in plan if p[0] in only]
    def done(name, kind):
        if full: return (state / name / "predictions" / f"{name}_test.npy").exists()
        return (state / name / "artifacts" / f"{name}_validation.json").exists()
    todo = [p for p in plan if not done(p[0], p[5])]
    print("todo:", [p[0] for p in todo], flush=True)
    if not todo: return {}
    raw = Path("/root/raw"); raw.mkdir(exist_ok=True)
    for split in ("train", "test"):                                   # reassemble the byte parts
        dst = raw / f"{split}.parquet"
        if not dst.exists():
            with open(dst, "wb") as out:
                for part in sorted(Path("/vol/arsen_raw").glob(f"{split}.parquet.part*")): out.write(part.read_bytes())
            h = hashlib.sha256(); h.update(dst.read_bytes()); assert h.hexdigest() == SHA[split], f"{split} sha mismatch"
    summary = json.loads((state / "summary.json").read_text()) if (state / "summary.json").exists() else {}
    for v in sorted({p[1] for p in todo}):                             # one feature cache per variant
        c = Path(f"/root/c_{v}"); c.mkdir(exist_ok=True); os.chdir(c)
        if not (c / "cache/schema.json").exists():
            for f in Path("/arsen1").glob("*.py"): shutil.copy(f, c / f.name)
            shutil.copy("/prune/prune_features.py", c / "prune_features.py"); t = time.time()
            sh([sys.executable, "-u", "prune_features.py", "--data", str(raw), "--out", "cache", "--drop",
                "drift137" if v == "pr" else "none"], state / "logs" / f"features_{v}.log")
            sch = json.loads((c / "cache/schema.json").read_text())
            summary[f"features_{v}"] = dict(minutes=round((time.time() - t) / 60, 1), ncols=len(sch["names"]),
                                            blocks={k: len(b) for k, b in sch["blocks"].items()})
            (state / "summary.json").write_text(json.dumps(summary, indent=1)); vol.commit(); print(summary[f"features_{v}"], flush=True)
    for name, v, d, script, args, kind in todo:
        w = Path(f"/root/w_{name}"); shutil.rmtree(w, ignore_errors=True); w.mkdir(); os.chdir(w)
        for f in Path(f"/arsen{d}").glob("*.py"): shutil.copy(f, w / f.name)
        shutil.copy("/prune/test_pred.py", w / "test_pred.py"); os.symlink(f"/root/c_{v}/cache", w / "cache")
        for sub in ("models", "artifacts", "predictions"): (w / sub).mkdir()
        if (state / name).exists(): shutil.copytree(state / name, w, dirs_exist_ok=True)
        a = args + ["--name", name, "--cutoff", V2_CUT]; t = time.time()
        if not (w / f"artifacts/{name}_validation.json").exists():
            sh([sys.executable, "-u", script, *a], state / "logs" / f"{name}.log")
            try: sh([sys.executable, "-u", "test_pred.py", name, kind], state / "logs" / f"{name}_testpred.log")
            except Exception as e:                                 # V2 verdict first; test preds can be redone from the saved model
                print("TEST_PRED FAILED", name, e, flush=True); np_ = w / f"predictions/{name}_valtest.npy"
                if not np_.exists(): (w / f"predictions/{name}_valtest_FAILED.txt").write_text(str(e))
            val = json.loads((w / f"artifacts/{name}_validation.json").read_text())
            summary[name] = dict(minutes=round((time.time() - t) / 60, 1), auc=val["auc"], rounds=val["rounds"],
                                 nfeat=val.get("features") or len(val.get("names", [])) or None)
        if full:                                                       # Siddhant's OK only
            vj = w / f"artifacts/{name}_validation.json"; val = json.loads(vj.read_text())
            if "rounds_v2" not in val: val["rounds_v2"] = val["rounds"]; val["rounds"] = int(round(val["rounds_v2"] * 1.155)); vj.write_text(json.dumps(val, indent=2))
            sh([sys.executable, "-u", script, *a, "--full"], state / "logs" / f"{name}_full.log")
            summary[name + "_full"] = dict(minutes=round((time.time() - t) / 60, 1), rounds=val["rounds"])
        shutil.copytree(w, state / name, dirs_exist_ok=True, ignore=shutil.ignore_patterns("cache", "*.py", "*.csv"))
        (state / "summary.json").write_text(json.dumps(summary, indent=1)); vol.commit()
        print(f"--- {name} {summary.get(name)}", flush=True)
    return summary
