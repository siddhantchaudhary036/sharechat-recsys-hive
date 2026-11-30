"""Idea 6b (ai-deep-research): extra seeds for Arsen's single-seed v1 models, his v1 scripts UNCHANGED (only
--name/--seed/--cutoff), V2 cut + full refit. Sibling of arsen_seeds_modal.py (v2). One container per model.
Feature cache read from tf-sharechat:/arsen_v2 (the cache his v1 run used here). Outputs: /arsen_v1_seeds/<model>/,
committed per step; restart skips finished steps. (verify_tabm.py row-invariance steps skipped for speed.)

  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy arsen_v1_seeds_modal.py   (profile modal-acct-k)
"""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import modal

from arsen_v1_modal import image, vol, TREES, NEURAL, V2_CUT, _sync

app = modal.App("arsen-v1-seeds")
ARGS = {a[1]: (s, a) for s, a in TREES}
ARGS.update({a[1]: ("tabm_train.py", a) for a in NEURAL})


@app.function(image=image.add_local_python_source("arsen_v1_modal"), gpu=["L40S", "A100-80GB", "H100"], cpu=8,
              memory=98304, timeout=3 * 3600, volumes={"/vol": vol}, retries=modal.Retries(max_retries=2, initial_delay=10.0))
def run_model(model: str, seeds: list):
    src, state = Path("/vol/arsen_v2"), Path(f"/vol/arsen_v1_seeds/{model}")
    (state / "logs").mkdir(parents=True, exist_ok=True)
    w = Path(f"/root/w_{model}"); shutil.rmtree(w, ignore_errors=True); w.mkdir(parents=True); os.chdir(w)
    for f in Path("/arsen").glob("*.py"): shutil.copy(f, w / f.name)
    vol.reload(); _sync(src, w, ["cache"])
    for d in ("models", "artifacts", "predictions"): (w / d).mkdir(exist_ok=True)
    _sync(state, w, ["models", "artifacts", "predictions"])
    script, base = ARGS[model]; summary = json.loads((state / "summary.json").read_text()) if (state / "summary.json").exists() else {}
    for s in seeds:
        name = f"{model}_s{s}"
        for tag, extra, marker in ((name, [], f"artifacts/{name}_validation.json"), (name + "_full", ["--full"], f"predictions/{name}_test.npy")):
            if (w / marker).exists(): print("skip", tag, flush=True); continue
            a = base + ["--name", name, "--seed", str(s), "--cutoff", V2_CUT] + extra
            t = time.time(); print(f"=== {tag}: python {script} {' '.join(a)}", flush=True)
            with open(state / "logs" / f"{tag}.log", "w") as log:
                p = subprocess.Popen([sys.executable, "-u", script, *a], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                for line in p.stdout: print(line, end="", flush=True); log.write(line); log.flush()
                rc = p.wait()
            if rc != 0: vol.commit(); raise RuntimeError(f"{tag} failed rc={rc}")
            _sync(w, state, ["models", "artifacts", "predictions"])
            summary[tag] = dict(minutes=round((time.time() - t) / 60, 1))
            if not extra:
                v = json.loads((w / marker).read_text()); summary[tag].update(auc=v.get("auc"), epochs=v.get("epochs"), rounds=v.get("rounds"))
            (state / "summary.json").write_text(json.dumps(summary, indent=1)); vol.commit()
            print(f"--- {tag} {summary[tag]}", flush=True)
    return summary
