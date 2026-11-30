"""Launch transformer jobs on the deployed Modal app `tf-pipeline` as ONE detached GPU container that runs them in
order (COMPUTE.md: one GPU job at a time; no separate queue container; survives this process / Wi-Fi). Jobs whose
result already exists on the volume are skipped; an interrupted seed resumes from its per-epoch checkpoint; the
container is retried on preemption. Jobs on the same fold reuse the prepared data (list them fold-major).
Usage:  python launch.py <wave> <config> [<config> ...]
        python launch.py PREP <fold> [<fold> ...]   CPU-only prep cache (FULL = full train + test parts); run it
                                                    first and let it finish: GPU jobs then load instead of preparing
  env FOLDS=K3,V2   folds (default K3), fold-major order
      FORCE=1       rerun even if a result exists
      KILL_REF=<config>   early-kill every arm whose curve trails <config>'s finished curve on the same fold
                          (results/<wave or REF_WAVE>/<config>__<fold>.json, pulled by collect.py; only applied to
                          arms with the same phase structure, i.e. the same `ssl` flag)
      DRY=1         print the jobs, spawn nothing
      FINAL=1 SEEDS=0,1,2  final_fit jobs (full train, test preds + CSV; never submitted)
Deploy first (after every edit of tf_*.py), from work/transformer/:
  $env:MODAL_PROFILE="<profile>"; $env:MODAL_IMAGE_BUILDER_VERSION="2025.06"; modal deploy tf_modal.py
"""
import os, sys, json
from pathlib import Path
DRY = bool(os.environ.get("DRY"))                       # DRY=1: print the job list, spawn nothing
assert DRY or os.environ.get("MODAL_PROFILE"), "set MODAL_PROFILE explicitly (check the account's spend limit first)"
from configs import CONFIGS

HERE = Path(__file__).parent
wave, names = sys.argv[1], sys.argv[2:]
folds = os.environ.get("FOLDS", "K3").split(",")


def resolve(c):
    """grouping="corrK" -> raw_groups = eda_tokens.py correlation clusters (fit on K1's fit window, train-only)."""
    c = dict(c); g = c.pop("grouping", "chunk")
    if g.startswith("corr"):
        c["raw_groups"] = json.loads((HERE / "results" / "corr_groups.json").read_text())[g[4:]]
    return c


def kill_ref(cfg, fold):
    ref = os.environ.get("KILL_REF")
    if not ref:
        return {}
    p = HERE / "results" / os.environ.get("REF_WAVE", wave) / f"{ref}__{fold}.json"
    r = json.loads(p.read_text())                       # fails loudly if the reference was not collected
    assert r["status"] == "ok", p
    if r["cfg"].get("ssl", True) != cfg.get("ssl", True):
        print(f"  {cfg['name']}__{fold}: no kill_ref (phase structure differs from {ref})"); return {}
    curve = {f"{h['phase']}@{h['epoch']}": h["auc"] for h in r["runs"][0]["hist"]}
    return {"kill_ref": curve}


if wave == "PREP":
    import tf_data
    specs = []
    for f in names:
        specs += ([dict(F=None, part="tr"), dict(F=None, part="te")] if f == "FULL" else [dict(F=tf_data.SCHEMES[f], part="tr")])
    if DRY:
        print(specs); sys.exit()
    import modal
    call = modal.Function.from_name(os.environ.get("TF_APP", "tf-pipeline"), "prep_cache").spawn(specs)
    print(f"CPU prep cache for {names}: call={call.object_id}"); sys.exit()
if os.environ.get("FINAL"):
    seeds = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]
    jobs = [{"fn": "final_fit", "cfg": {**resolve(CONFIGS[n]), "name": n, "wave": "FINAL", "seeds": seeds,
                                        **({"force": True} if os.environ.get("FORCE") else {})}} for n in names]
else:
    jobs = []
    for f in folds:
        for n in names:
            c = {**resolve(CONFIGS[n]), "name": n, "wave": wave, "fold": f,
                 **({"force": True} if os.environ.get("FORCE") else {})}
            c.update(kill_ref(c, f)); jobs.append({"fn": "train_fold", "cfg": c})
if DRY:
    print(json.dumps([{**j, "cfg": {k: (f"<{len(v)} entries>" if k in ("raw_groups", "kill_ref", "drop_cols") else v)
                                    for k, v in j["cfg"].items()}} for j in jobs], indent=1)); sys.exit()
import modal
fn = modal.Function.from_name(os.environ.get("TF_APP", "tf-pipeline"), "run_jobs")
call = fn.spawn(jobs)
print(f"one GPU container, {len(jobs)} jobs in order: "
      f"{[j['cfg']['name'] + '__' + j['cfg'].get('fold', 'FULL') + (' [kill_ref]' if 'kill_ref' in j['cfg'] else '') for j in jobs]}"
      f"  call={call.object_id}")
