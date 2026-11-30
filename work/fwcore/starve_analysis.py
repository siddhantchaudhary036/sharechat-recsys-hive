"""Which columns are starved by column sampling? total_gain share + tree coverage per feature, saved full-refit boosters."""
import json, glob, re, numpy as np, xgboost as xgb, collections
keep = json.load(open("out/timescreen/upload/keep630_of767.json")); names = json.load(open("out/fe_hunt/full/names.json"))
core = [i for i, j in enumerate(keep) if j < 685]
out = {}
for fam, cols, c in (("stablecore", core, .5), ("bagcs", list(range(630)), .6)):
    paths = sorted(glob.glob(f"out/timescreen/full/FULL_{fam}_s*_model.json"))
    G = collections.Counter(); C = collections.Counter(); ntree = 0
    for p in paths:
        b = xgb.Booster(); b.load_model(p)
        for k, v in b.get_score(importance_type="total_gain").items(): G[int(k[1:])] += v
        for t in b.get_dump():
            ntree += 1
            for k in set(re.findall(r"\[f(\d+)<", t)): C[int(k)] += 1
    tot = sum(G.values()); rows = []
    for k, g in G.most_common(15):
        rows.append(dict(pos=k, name=names[keep[cols[k]]], gain_share=round(g / tot, 4), tree_cov=round(C[k] / ntree, 3)))
    out[fam] = dict(models=len(paths), trees=ntree, colsample=c, top=rows)
    print(fam, len(paths), "models", ntree, "trees, colsample", c)
    for r in rows: print("  ", r)
json.dump(out, open("work/fwcore/starve_analysis.json", "w"), indent=1)
