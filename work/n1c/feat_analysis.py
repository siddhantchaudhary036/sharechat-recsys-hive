"""Feature analysis of saved V2 boosters (CPU): gain share per feature for plain XGB (X0 s2/s3), fw54 (n2 s0/s1 + X54 s2/s3),
no column sampling (cs10 s0/s1), arm C (CA / CB). Starvation index = gain share with colsample 1.0 / plain share."""
import json, glob, os, numpy as np, xgboost as xgb
D = "out/n1c/boosters"
def share(files):
    acc = {}
    for f in files:
        g = xgb.Booster(model_file=f).get_score(importance_type="total_gain"); t = sum(g.values())
        for k, v in g.items(): acc[k] = acc.get(k, 0) + v / t / len(files)
    return acc
S = {"plain": share([f"{D}/X0_s2.ubj", f"{D}/X0_s3.ubj"]), "fw54": share([f"{D}/n2_fw54_s0.ubj", f"{D}/n2_fw54_s1.ubj", f"{D}/X54_s2.ubj", f"{D}/X54_s3.ubj"]),
     "cs10": share([f"{D}/n2_cs10_s0.ubj", f"{D}/n2_cs10_s1.ubj"]), "CA": share([f"{D}/CA_s0.ubj", f"{D}/CA_s1.ubj"]), "CB": share([f"{D}/CB_s0.ubj", f"{D}/CB_s1.ubj"])}
nf = len(xgb.Booster(model_file=f"{D}/X0_s2.ubj").feature_names)
print("n features", nf, "| used by plain", len(S["plain"]), "| zero-gain in plain", nf - len(S["plain"]))
top = sorted(S["plain"], key=lambda k: -S["plain"][k])[:25]
print(f"{'feature':22s} plain   fw54    cs10    CA      CB     starve(cs10/plain)")
for k in top: print(f"{k:22s} " + " ".join(f"{S[m].get(k, 0):.4f}" for m in ("plain", "fw54", "cs10", "CA", "CB")) + f"  {S['cs10'].get(k, 0) / S['plain'][k]:.2f}")
cum = np.cumsum(sorted(S["plain"].values(), reverse=True)); print("plain: #features for 50/80/95/99% gain:", [int(np.searchsorted(cum, q) + 1) for q in (.5, .8, .95, .99)])
# biggest starvation among features with >= 0.3% plain share
st = sorted(((S["cs10"].get(k, 0) / v, k, v) for k, v in S["plain"].items() if v >= 0.003), reverse=True)
print("most starved (share >= .3%):", [(k, round(r, 2), round(v, 4)) for r, k, v in st[:8]])
print("least starved:", [(k, round(r, 2), round(v, 4)) for r, k, v in st[-6:]])
for m in ("CA", "CB"):
    n1 = sorted(((v, k) for k, v in S[m].items() if k.startswith("n1_")), reverse=True)
    us = sum(v for v, k in n1 if "_user_" in k); vs = sum(v for v, k in n1 if "_video_" in k)
    print(f"{m}: n1 total {us + vs:.4f} (user-space {us:.4f}, video-space {vs:.4f}); top:", [(k, round(v, 4)) for v, k in n1[:8]])
# family shares
fam = lambda k: "latent/xdot" if k.startswith(("latent", "xdot")) else ("emb_pca" if "pca" in k else ("n1" if k.startswith("n1_") else ("te/enc" if k.startswith(("te_", "enc", "cnt")) else "raw")))
for m in ("plain", "fw54", "CA"):
    f = {}
    for k, v in S[m].items(): f[fam(k)] = f.get(fam(k), 0) + v
    print(m, "family shares", {a: round(b, 3) for a, b in sorted(f.items(), key=lambda x: -x[1])})
json.dump(S, open("work/n1c/feat_analysis.json", "w"))
