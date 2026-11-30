"""Mirror the Arsen-v2 run from tf-sharechat:/arsen_v2 to out/arsen_v2/ and organise it by model, with a manifest.

Layout written:
  out/arsen_v2/<model>/v2/      V2-fold model file(s) + valid preds + validation report (+ importance, preprocessing)
  out/arsen_v2/<model>/full/    full-train refit model file(s) + test preds (.npy and id,watched .csv) + refit checks
  out/arsen_v2/logs/            one log per step;  out/arsen_v2/summary.json (minutes + V2 AUC per step)
  out/arsen_v2/MANIFEST.md      every file: size, sha256[:12], what it is
The feature cache (~13 GB of .npy) stays on the volume (tf-sharechat:/arsen_v2/cache); only test_meta.parquet (ids) and
schema.json are copied. Re-runnable: already-downloaded files are re-fetched only if missing.
Usage (repo root): python work/arsen_port/download_all.py
"""
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VER = sys.argv[1] if len(sys.argv) > 1 else "arsen_v2"
OUT = ROOT / "out" / VER; RAW = OUT / "_raw"
env = {**os.environ, "MODAL_PROFILE": "modal-acct-k", "PYTHONIOENCODING": "utf-8", "MSYS_NO_PATHCONV": "1"}
MODELS_V1 = {"corrected_d5": "XGBoost depth 5 (rich, no raw dates)", "corrected_d8": "XGBoost depth 8 colsample .45",
             "corrected_cat": "CatBoost depth 7 native cats (GPU)", "tabm_ple": "TabM k16 w256 PLE16", "tabm_ple32": "TabM k32 w384 PLE16",
             "tabm_rawple": "TabM raw block, PLE no-act, seed 17", "tabm_raw42": "TabM raw block, PLE no-act, seed 42",
             "tabm_raw48": "TabM raw block, PLE48 no-act, seed 2026"}
MODELS = {"d3_101": "XGBoost depth 3 (rich block, no raw dates)", "lgb31ord": "LightGBM 31 leaves, ordinal categories",
          "mini101": "TabM-mini rich block, log norm, 32 bins, k32 w384", "miniraw101": "TabM-mini raw block (+448 emb dims), quantile norm, k16 w256",
          "minitop250": "TabM-mini on top-250 XGB-gain features, k32 w256"}


def vget(rel, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["modal", "volume", "get", "--force", "tf-sharechat", f"/{os.environ.get('ARSEN_VOLDIR', VER)}/{rel}", str(dst)], env=env, capture_output=True, text=True)
    return r.returncode == 0


def vls(rel):
    r = subprocess.run(["modal", "volume", "ls", "--json", "tf-sharechat", f"/{os.environ.get('ARSEN_VOLDIR', VER)}/{rel}"], env=env, capture_output=True, text=True)
    try: return [Path(e["Filename"]).name for e in json.loads(r.stdout) if e.get("Type", "file") == "file"]
    except Exception: return []

if VER == "arsen_v1": MODELS = MODELS_V1

for d in ("models", "artifacts", "predictions", "logs"):
    for f in vls(d):
        if not (RAW / d / f).exists(): vget(f"{d}/{f}", RAW / d / f)
for f in ("summary.json", "cache/test_meta.parquet", "cache/schema.json"): vget(f, RAW / f)

# organise: copy (not move) from _raw into per-model folders
desc = {}
for m, what in MODELS.items():
    for src_dir in ("models", "artifacts", "predictions"):
        for f in sorted((RAW / src_dir).glob(f"{m}*")):
            if f.name.startswith(m + "_") is False and f.name != f"{m}.csv": continue
            phase = "full" if ("_full" in f.name or "_test" in f.name or "_submission" in f.name or "_verification" in f.name
                               or f.name == f"{m}.csv") else "v2"
            dst = OUT / m / phase / f.name; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, dst)
            desc[dst] = f"{what}: {phase} {src_dir[:-1]}"
for f in sorted((RAW / "logs").glob("*.log")):
    dst = OUT / "logs" / f.name; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, dst); desc[dst] = "step log"
for f in ("summary.json", "cache/test_meta.parquet", "cache/schema.json"):
    if (RAW / f).exists():
        dst = OUT / Path(f).name; shutil.copy2(RAW / f, dst); desc[dst] = {"summary.json": "minutes + V2 AUC per step",
            "test_meta.parquet": "test ids in prediction order", "schema.json": "feature names / blocks / category maps"}[Path(f).name]

summary = json.loads((OUT / "summary.json").read_text()) if (OUT / "summary.json").exists() else {}
lines = [f"# {VER}: Arsen on our V2 fold (his code unchanged, cutoff 2026-10-28 04:47:06.843 = 1,150,000 fit rows)", "",
         f"Source: tf-sharechat:/{VER} (Modal modal-acct-k). Code: work/arsen_port/. Feature cache stays on the volume.", "",
         "| model | V2 AUC | V2 step min | full refit min |", "|---|---|---|---|"]
for m in MODELS:
    v, fu = summary.get(m, {}), summary.get(m + "_full", {})
    lines.append(f"| {m} | {v.get('auc', float('nan')):.5f} | {v.get('minutes', '')} | {fu.get('minutes', '')} |" if v else f"| {m} | pending | | |")
lines += ["", "| file | size | sha256[:12] | what |", "|---|---|---|---|"]
for p in sorted(desc, key=str):
    lines.append(f"| {p.relative_to(OUT).as_posix()} | {p.stat().st_size:,} | {hashlib.sha256(p.read_bytes()).hexdigest()[:12]} | {desc[p]} |")
(OUT / "MANIFEST.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines[:12])); print(f"... {len(desc)} files organised under {OUT}")
