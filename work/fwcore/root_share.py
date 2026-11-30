"""Root-split share per feature: a column picked as root in ~colsample of trees is 'chosen whenever available' = starved."""
import json, glob, re, collections, xgboost as xgb
keep = json.load(open("out/timescreen/upload/keep630_of767.json")); names = json.load(open("out/fe_hunt/full/names.json"))
core = [i for i, j in enumerate(keep) if j < 685]; res = {}
for fam, cols in (("stablecore", core), ("bagcs", list(range(630)))):
    R = collections.Counter(); D2 = collections.Counter(); n = 0
    for p in sorted(glob.glob(f"out/timescreen/full/FULL_{fam}_s*_model.json")):
        b = xgb.Booster(); b.load_model(p)
        for t in b.get_dump():
            n += 1; lines = t.split("\n"); R[int(re.match(r"0:\[f(\d+)<", lines[0]).group(1))] += 1
            for l in lines[1:]:
                m = re.match(r"\t([12]):\[f(\d+)<", l)
                if m: D2[int(m.group(2))] += 1
    res[fam] = [(names[keep[cols[k]]], k, round(v / n, 3), round(D2[k] / (2 * n), 3)) for k, v in R.most_common(8)]
    print(fam, n); [print("  ", r) for r in res[fam]]
json.dump(res, open("work/fwcore/root_share.json", "w"), indent=1)
