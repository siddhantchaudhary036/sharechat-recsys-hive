"""Pull transformer result JSONs from the volume into results/<wave>/ and print the fold table + blend deltas.
Usage:  python collect.py <wave>
Columns: transformer AUC, best phase@epoch, TabM b32 / XGB AUC on the same rows, corr with each, best 2-way blend
delta over each reference, and the 3-way (transformer + TabM + XGB) delta over the best TabM+XGB blend.
"""
import os, sys, json
from pathlib import Path
assert os.environ.get("MODAL_PROFILE"), "set MODAL_PROFILE explicitly"
import modal

wave = sys.argv[1]
vol = modal.Volume.from_name(os.environ.get("NN_VOL", "sid-sharechat"))
local = Path(__file__).parent / "results" / wave; local.mkdir(parents=True, exist_ok=True)
rows = []
for e in vol.listdir(f"tf/results/{wave}"):
    if not e.path.endswith(".json"):
        continue
    r = json.loads(b"".join(vol.read_file(e.path)))
    (local / Path(e.path).name).write_text(json.dumps(r, indent=1))
    rows.append(r)
for r in sorted(rows, key=lambda r: (r["name"], r["fold"])):
    if r["status"] != "ok":
        print(f"{r['name']:16s} {r['fold']}: ERROR\n{r['error'][-1200:]}"); continue
    b = r.get("blend", {}); tm, xg, tw = b.get("tabm", {}), b.get("xgb", {}), b.get("three_way", {})
    ph = r["runs"][0]["phase_best"]
    print(f"{r['name']:16s} {r['fold']}: tf {r['auc']:.5f} best {r['best']} phases "
          f"{ {k: round(v['auc'], 5) for k, v in ph.items()} } top/rest {r['auc_top_author']:.4f}/{r['auc_rest']:.4f} "
          f"| tabm {tm.get('auc', float('nan')):.5f} corr {tm.get('corr', float('nan')):.3f} "
          f"d2 {tm.get('best_delta_vs_ref', float('nan')):+.5f} @{tm.get('best_w')} "
          f"| xgb {xg.get('auc', float('nan')):.5f} corr {xg.get('corr', float('nan')):.3f} "
          f"| 3way {tw.get('best_delta_vs_tabm_xgb', float('nan')):+.5f} @{tw.get('best')} "
          f"| {r['minutes']:.1f} min, {r['n_tokens']} tokens, {r['n_params']:,} params"
          + (f" | KILLED: {r['killed']}" if any(r.get("killed") or []) else ""))
    h = [x for run in r["runs"] for x in run["hist"]]
    sec = sorted(x["sec"] for x in h); gb = max((x.get("gpu_gb", 0) for x in h), default=0)
    bs = r.get("blend_snap", {}).get("three_way", {})
    print(f"{'':16s}     snapshot {r.get('auc_snap') or float('nan'):.5f} ({r.get('snap_best')}) 3way "
          f"{bs.get('best_delta_vs_tabm_xgb', float('nan')):+.5f} | median {sec[len(sec)//2]:.0f} s/epoch, peak GPU {gb:.1f} GB, "
          f"best epochs {[x['best'] for x in r['runs']]}")
try:
    print("container job log:", json.loads(b"".join(vol.read_file("tf/queue_last.json"))))
except Exception:
    pass
