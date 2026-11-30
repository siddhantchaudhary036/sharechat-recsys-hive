"""Pull NN result JSONs from the volume into results/<wave>/ and print the fold table + blend vs sid's XGB.
Usage:  python collect.py <wave> [ref_config]
Keep rule (same as sid): mean paired delta >= 0.0003 over the 4 folds AND better on >= 3 of 4 folds.
"""
import os, sys, json
from pathlib import Path
os.environ.setdefault("MODAL_PROFILE", "modal-acct-s")  # override with $env:MODAL_PROFILE
import modal

wave = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else None
FOLDS = ["K1", "V1", "K3", "V2"]
vol = modal.Volume.from_name(os.environ.get("NN_VOL", "sid-sharechat"))
local = Path(__file__).parent / "results" / wave; local.mkdir(parents=True, exist_ok=True)
_Y = None


def _get_npy(path):
    import io, numpy as np
    return np.load(io.BytesIO(b"".join(vol.read_file(path))))


def blend_offline(wave, name, rows):
    """Prob-average blend of NN and sid's XGB on each fold's validation rows, weight grid 0..1 (w = NN weight).
    Fixed weights across folds (no per-fold tuning). Reports mean AUC per weight and the NN-alone / XGB-alone ends."""
    global _Y
    import numpy as np
    from sklearn.metrics import roc_auc_score
    if _Y is None:
        _Y = _get_npy("cache/y.npy")
    ws = np.round(np.arange(0, 1.0001, 0.1), 2); tab = np.zeros((4, len(ws)))
    for i, r in enumerate(rows):
        F = r["F"]; yv = _Y[F:]
        pn = _get_npy(f"nn/results/{wave}/{name}__{r['fold']}_va.npy"); px = _get_npy(f"results/CV/43ac4112__{r['fold']}_va.npy")
        for j, w in enumerate(ws):
            tab[i, j] = roc_auc_score(yv, (1 - w) * px + w * pn)
    m = tab.mean(0); jb = int(m.argmax())
    print("  blend (w=NN weight, mean of 4 folds): " + " ".join(f"{w:.1f}:{a:.5f}" for w, a in zip(ws, m)))
    print(f"  best fixed w={ws[jb]:.1f} -> {m[jb]:.5f} | vs XGB alone {m[jb]-m[0]:+.5f} | vs NN alone {m[jb]-m[-1]:+.5f} "
          f"| per-fold gain over NN alone {[round(x, 5) for x in tab[:, jb] - tab[:, -1]]}")


res = {}
for e in vol.listdir(f"nn/results/{wave}"):
    if not e.path.endswith(".json"):
        continue
    r = json.loads(b"".join(vol.read_file(e.path)))
    (local / Path(e.path).name).write_text(json.dumps(r, indent=1))
    res.setdefault(r["name"], {})[r["fold"]] = r

for n, fr in sorted(res.items()):
    print(f"\n== {wave}/{n}")
    for f in FOLDS:
        r = fr.get(f)
        if r is None:
            print(f"  {f}: (pending)"); continue
        if r["status"] != "ok":
            print(f"  {f}: ERROR\n{r['error'][-1500:]}"); continue
        x = r.get("xgb", {})
        print(f"  {f}: nn {r['auc']:.5f} seeds {[round(a, 5) for a in r['auc_seeds']]} ep {r['best_epochs']} "
              f"top/rest {r['auc_top_author']:.4f}/{r['auc_rest']:.4f} | xgb {x.get('auc', float('nan')):.5f} "
              f"corr {x.get('corr', float('nan')):.3f} blend w0.8 {x.get('blend_prob', {}).get('w0.8', float('nan')):.5f} "
              f"best {x.get('best_w')} d {x.get('best_delta', float('nan')):+.5f} | {r['minutes']:.1f} min")
    ok = [fr[f] for f in FOLDS if f in fr and fr[f]["status"] == "ok"]
    if len(ok) == 4:
        mean = sum(r["auc"] for r in ok) / 4
        line = f"  MEAN nn {mean:.5f}"
        if all("xgb" in r for r in ok):
            xm = sum(r["xgb"]["auc"] for r in ok) / 4
            for w in ["w0.6", "w0.8"]:
                if not all(w in r["xgb"]["blend_prob"] for r in ok):
                    continue
                bm = sum(r["xgb"]["blend_prob"][w] for r in ok) / 4
                line += f" | blend {w} {bm:.5f} (d {bm - xm:+.5f})"
            line += f" | xgb {xm:.5f}"
        print(line)
        if os.environ.get("BLEND", "1") == "1":
            blend_offline(wave, n, ok)
        if ref and n != ref and ref in res and all(f in res[ref] for f in FOLDS):
            d = [fr[f]["auc"] - res[ref][f]["auc"] for f in FOLDS]
            keep = sum(d) / 4 >= 0.0003 and sum(x > 0 for x in d) >= 3
            print(f"  vs {ref}: paired d {[round(x, 5) for x in d]} mean {sum(d)/4:+.5f} -> {'KEEP' if keep else 'discard'}")
