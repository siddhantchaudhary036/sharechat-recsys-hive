"""Launch nn-pipeline on Kaggle (T4). All NN GPU work runs here (Siddhant, 2026-11-23 21:40).

  python kaggle_launch.py cache                          # CPU kernel: build the array cache once (no GPU quota)
  python kaggle_launch.py train W5 c4,c4_hct V2          # GPU kernel: configs x folds, run one after another
  python kaggle_launch.py final NAME CONFIG EPOCHS NSEEDS
  python kaggle_launch.py status [cache|train]
  python kaggle_launch.py pull                           # results -> results/<wave>/, fold preds -> out/nn/oof/
  python kaggle_launch.py resume                         # pull, then publish checkpoints as dataset nn-resume

Options (env): TIMEOUT=seconds (default 21600), RESUME=1 (attach nn-resume), FORCE=1 (allow a push while another
of the account's GPU kernels runs: never use it to break the 1-GPU-job rule), OVER='{"epochs":2}' (cfg override).
Serialization (COMPUTE.md, hard rule): one GPU kernel at a time. `train`/`final` refuse to push while any GPU kernel
of this account is queued or running. Jobs inside one kernel run strictly in order.
"""
import os, sys, json, subprocess, shutil, tarfile, time, glob, csv, io, datetime as dt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
USER = os.environ.get("KAGGLE_USER", "siddhant1104")
K_CACHE, K_TRAIN, D_RESUME = f"{USER}/nn-cache", f"{USER}/nn-train", f"{USER}/nn-resume"
BUILD = os.path.join(ROOT, "out", "nn", "kaggle_build")
PULL = os.path.join(ROOT, "out", "nn", "kaggle_pull")
sys.path.insert(0, HERE)


def sh(args, check=True):
    r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and r.returncode != 0:
        raise SystemExit(f"FAILED: {' '.join(args)}\n{r.stdout}\n{r.stderr}")
    return r.stdout + r.stderr


def script(spec):
    from kaggle_parts import HEADER, RUNNER
    src = open(os.path.join(HERE, "nn_modal.py"), encoding="utf-8").read()
    cfgs = open(os.path.join(HERE, "configs.py"), encoding="utf-8").read()
    return "\n".join([HEADER, src, "\n# === configs.py ===", cfgs, f"\nKAGGLE_SPEC = {json.dumps(spec)}\n", RUNNER])


def write_kernel(kid, title, spec, gpu, kernel_sources=(), dataset_sources=()):
    d = os.path.join(BUILD, kid.split("/")[1]); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    code = os.path.join(d, "kernel.py")
    open(code, "w", encoding="utf-8").write(script(spec))
    meta = dict(id=kid, title=title, code_file="kernel.py", language="python", kernel_type="script", is_private=True,
                enable_gpu=gpu, enable_tpu=False, enable_internet=False, competition_sources=["sharechat"],
                kernel_sources=list(kernel_sources), dataset_sources=list(dataset_sources), model_sources=[], keywords=[])
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    return d


def status(kid):
    return sh(["kaggle", "kernels", "status", kid], check=False).strip()


def busy_kernels(gpu=True):
    """Kernels of this account run in the last 24h that are queued/running, of the given class (GPU or CPU)."""
    out = sh(["kaggle", "kernels", "list", "--mine", "--page-size", "100", "--csv"], check=False)
    busy = []
    try:
        rows = list(csv.DictReader(io.StringIO(out)))
    except Exception:
        rows = []
    now = dt.datetime.utcnow()
    for r in rows:
        try:
            t = dt.datetime.fromisoformat(r.get("lastRunTime", "")[:19])
        except Exception:
            continue
        if now - t > dt.timedelta(hours=24):
            continue
        st = status(r["ref"]).lower()
        if "running" in st or "queued" in st:
            tmp = os.path.join(BUILD, "_meta_check"); shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
            sh(["kaggle", "kernels", "pull", r["ref"], "-p", tmp, "-m"], check=False)
            try:
                m = json.load(open(os.path.join(tmp, "kernel-metadata.json")))
            except Exception:
                m = {"enable_gpu": True}                 # unknown -> assume GPU (fail safe)
            if bool(m.get("enable_gpu")) == gpu:
                busy.append(f'{r["ref"]}: {st}')
    return busy


def push(d, gpu):
    args = ["kaggle", "kernels", "push", "-p", d, "-t", os.environ.get("TIMEOUT", "21600")]
    if gpu:
        args += ["--accelerator", "NvidiaTeslaT4"]
    print(sh(args))


def guard(gpu=True):
    """COMPUTE.md hard cap: at most one GPU and one CPU notebook running on the account."""
    busy = busy_kernels(gpu)
    if busy and not os.environ.get("FORCE"):
        raise SystemExit(f"REFUSED (COMPUTE.md: 1 {'GPU' if gpu else 'CPU'} notebook at a time). Busy: " + "; ".join(busy))


def resume_sources():
    return [D_RESUME] if os.environ.get("RESUME") else []


def cmd_cache():
    guard(gpu=False)
    d = write_kernel(K_CACHE, "nn-cache", {"mode": "cache"}, gpu=False)
    push(d, gpu=False)


def cmd_train(wave, configs, folds):
    from configs import CONFIGS
    over = json.loads(os.environ.get("OVER", "{}"))
    jobs = []
    for c in configs.split(","):
        assert c in CONFIGS, f"unknown config {c}"
        for f in folds.split(","):
            jobs.append(dict(fn="train_fold", config=c, name=c, wave=wave, fold=f, over=over))
    guard()
    d = write_kernel(K_TRAIN, "nn-train", {"mode": "train", "jobs": jobs}, gpu=True,
                     kernel_sources=[K_CACHE], dataset_sources=resume_sources())
    print("jobs:", [f'{j["name"]}__{j["fold"]}' for j in jobs])
    push(d, gpu=True)


def cmd_final(name, config, epochs, nseeds):
    over = json.loads(os.environ.get("OVER", "{}"))
    over.update(final_epochs=float(epochs) if "." in epochs else int(epochs), seeds=list(range(int(nseeds))))
    jobs = [dict(fn="final_fit", config=config, name=name, wave="FINAL", over=over)]
    guard()
    d = write_kernel(K_TRAIN, "nn-train", {"mode": "train", "jobs": jobs}, gpu=True,
                     kernel_sources=[K_CACHE], dataset_sources=resume_sources())
    push(d, gpu=True)


def cmd_pull():
    dest = os.path.join(PULL, time.strftime("%Y%m%d-%H%M%S")); os.makedirs(dest)
    print(sh(["kaggle", "kernels", "output", K_TRAIN, "-p", dest, "--force"], check=False)[-2000:])
    nn = next(iter(glob.glob(os.path.join(dest, "**", "results"), recursive=True)), None)
    if nn:
        for f in glob.glob(os.path.join(nn, "*", "*.json")):
            wave = os.path.basename(os.path.dirname(f)); os.makedirs(os.path.join(HERE, "results", wave), exist_ok=True)
            shutil.copy(f, os.path.join(HERE, "results", wave, os.path.basename(f)))
        oof = os.path.join(ROOT, "out", "nn", "oof"); os.makedirs(oof, exist_ok=True)
        for f in glob.glob(os.path.join(nn, "*", "*_va.npy")):
            shutil.copy(f, os.path.join(oof, os.path.basename(f)))
    for q in glob.glob(os.path.join(dest, "**", "queue_last.json"), recursive=True):
        print(open(q).read())
    for f in glob.glob(os.path.join(dest, "**", "sub", "*"), recursive=True):
        os.makedirs(os.path.join(ROOT, "out", "nn", "sub"), exist_ok=True)
        shutil.copy(f, os.path.join(ROOT, "out", "nn", "sub", os.path.basename(f)))
    print("pulled ->", dest)
    return dest


def cmd_resume():
    dest = cmd_pull()
    nn = next(iter(glob.glob(os.path.join(dest, "**", "nn"), recursive=True)), None) or dest
    d = os.path.join(BUILD, "nn-resume"); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    with tarfile.open(os.path.join(d, "nn_resume.tar"), "w") as tf:
        for sub in ("ckpt", "results", "sub"):
            if os.path.isdir(os.path.join(nn, sub)):
                tf.add(os.path.join(nn, sub), arcname=sub)
    json.dump(dict(title="nn-resume", id=D_RESUME, licenses=[{"name": "CC0-1.0"}]),
              open(os.path.join(d, "dataset-metadata.json"), "w"))
    exists = "ready" in sh(["kaggle", "datasets", "status", D_RESUME], check=False).lower()
    print(sh(["kaggle", "datasets", "version", "-p", d, "-m", "resume"] if exists else ["kaggle", "datasets", "create", "-p", d]))
    print("next: RESUME=1 python kaggle_launch.py train ... (same jobs) once the dataset version is ready")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    if a[0] == "cache":
        cmd_cache()
    elif a[0] == "train":
        cmd_train(*a[1:4])
    elif a[0] == "final":
        cmd_final(*a[1:5])
    elif a[0] == "status":
        print(status(K_CACHE if a[1:] == ["cache"] else K_TRAIN))
    elif a[0] == "pull":
        cmd_pull()
    elif a[0] == "resume":
        cmd_resume()
    else:
        raise SystemExit(__doc__)
