"""Build the blended submission from the legs' FULL-train test CSVs (downloaded to out/merge/test/<leg>.csv).

Blend = weighted mean of logits with the final Caruana weights in work/merge/results/caruana.json, mapped back with
the sigmoid. Verified against sample_submission.csv: same ids, same order, one row each, values finite in [0, 1].
Usage: python work/merge/make_sub.py [caruana_result.json]   -> out/merge/submission_<hash8>.csv (+ .json report)
Test CSV per leg = legs.json "test" path.
"""
import json, hashlib
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/merge"; OUT.mkdir(parents=True, exist_ok=True)
import sys
cj = json.loads((ROOT / "work/merge/results" / (sys.argv[1] if len(sys.argv) > 1 else "caruana.json")).read_text())
SPEC = json.loads((ROOT / "work/merge/legs.json").read_text())
W = {l: w for l, w in cj["final"]["weights"].items() if w > 0}
ss = pd.read_csv(ROOT / "data/sharechat/sample_submission.csv")


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


Z, rep = {}, {"weights": W, "legs": {}}
for l in W:
    f = ROOT / SPEC[l]["test"]
    d = pd.read_csv(f)
    assert len(d) == len(ss) and d["id"].is_unique and set(d["id"]) == set(ss["id"]), l
    p = d.set_index("id")["watched"].reindex(ss["id"]).to_numpy()
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all(), l
    Z[l] = logit(p)
    rep["legs"][l] = dict(file=str(f.relative_to(ROOT)), sha1=hashlib.sha1(f.read_bytes()).hexdigest()[:12], mean=float(p.mean()))
legs = list(Z)
rep["test_logit_corr"] = {f"{a}-{b}": float(np.corrcoef(Z[a], Z[b])[0, 1]) for i, a in enumerate(legs) for b in legs[i + 1:]}
z = sum(W[l] * Z[l] for l in legs) / sum(W.values())
pb = 1 / (1 + np.exp(-z))
sub = pd.DataFrame({"id": ss["id"].to_numpy(), "watched": pb})
assert len(sub) == len(ss) and (sub["id"].to_numpy() == ss["id"].to_numpy()).all()
assert np.isfinite(pb).all() and (pb >= 0).all() and (pb <= 1).all()
tmp = OUT / "submission_tmp.csv"; sub.to_csv(tmp, index=False)
h = hashlib.sha1(tmp.read_bytes()).hexdigest()[:8]
dst = OUT / f"submission_{h}.csv"; tmp.replace(dst)
rep.update(file=str(dst.relative_to(ROOT)), sha1_8=h, rows=len(sub), mean=float(pb.mean()))
(OUT / f"submission_{h}.json").write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))
