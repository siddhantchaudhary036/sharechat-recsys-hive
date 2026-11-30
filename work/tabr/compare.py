"""Compare arms on the local folds: last-epoch AUC (pre-declared metric) per fold and mean; delta vs a reference arm."""
import glob, json, os, sys
from collections import defaultdict
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
res = defaultdict(dict)
for p in glob.glob(os.path.join(R, "*.json")):
    j = json.load(open(p))
    if "arm" not in j:
        continue
    res[j["arm"]].setdefault(j["fold"], []).append(j["last"])
ref = sys.argv[1] if len(sys.argv) > 1 else None
folds = ["K1", "V1", "K3", "V2"]
for arm in sorted(res, key=lambda a: os.path.getmtime(glob.glob(os.path.join(R, f"{a}__*.json"))[0])):
    r = {f: sum(v) / len(v) for f, v in res[arm].items()}
    fs = [f for f in folds if f in r]
    line = f"{arm:28s} " + " ".join(f"{f} {r[f]:.5f}" for f in fs) + f"  mean {sum(r[f] for f in fs)/len(fs):.5f}"
    if ref and ref in res and arm != ref:
        rr = {f: sum(v) / len(v) for f, v in res[ref].items()}
        common = [f for f in fs if f in rr]
        if common:
            d = [r[f] - rr[f] for f in common]
            line += f"  | vs {ref}: {sum(d)/len(d):+.5f} ({sum(x > 0 for x in d)}/{len(d)} up)"
    print(line)
