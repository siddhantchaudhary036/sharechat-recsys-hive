"""Sam's idea B (Siddhant OK 19:20): do segment score LEVELS mis-order cross-segment pairs in global AUC?
CPU, V2 only, no files written except results/segment_audit.json.
Segments (defined against the fit window only = a train statistic, row-independent):
  top_author : author (feature23) == the most frequent author in fit rows [0, 1.15M)
  seen_user  : user (feature5) appears in fit rows
  seen_item  : item (feature18) appears in fit rows
Base = B6_swap_ourxgb_for_new (V2 0.84183). Fix = per-segment additive logit offsets, fitted on V2 h1 by logloss with the
base logit as a fixed offset; judged on h2 (+ the 4 h2 blocks of 8). Sign check: same offsets fitted on h2 alone.
  python work/timescreen/segment_audit.py
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score as A

ROOT = Path(__file__).resolve().parents[2]
src = (ROOT / "work/timescreen/blends.py").read_text().split("if S1: C[\"ref_S1_all19\"] = S1")[0]
g = {"__file__": str(ROOT / "work/timescreen/blends.py"), "__name__": "x"}; exec(compile(src, "blends.py", "exec"), g)
V, C, yv, S, H = g["V"], g["C"], g["yv"], g["S"], g["H"]
legs = C["B6_swap_ourxgb_for_new"]; p = sum(V[l] for l in legs) / len(legs)
z = np.log(p / (1 - p)); N = len(yv); h1, h2 = np.arange(H), np.arange(H, N)
blocks = np.array_split(np.arange(N), 8)

STR = json.load(open(ROOT / "out/sid/eda_artifacts.json"))["STR_COLS"]
Cd = np.load(ROOT / "out/sid/tr_codes.npy", mmap_mode="r")
def col(c): return np.asarray(Cd[:, STR.index(c)])
au, us, it = col("feature23"), col("feature5"), col("feature18")
vals, cnt = np.unique(au[:S], return_counts=True); top = vals[np.argmax(cnt)]
F = {"top_author": (au[S:] == top),
     "seen_user": np.isin(us[S:], np.unique(us[:S])),
     "seen_item": np.isin(it[S:], np.unique(it[:S]))}
F = {k: v.astype(float) for k, v in F.items()}
out = {"base": dict(v2=A(yv, p), h1=A(yv[h1], p[h1]), h2=A(yv[h2], p[h2])), "top_author_share_fit": float(np.mean(au[:S] == top))}
print(f"B6 V2 {out['base']['v2']:.5f} h1 {out['base']['h1']:.5f} h2 {out['base']['h2']:.5f}; top author = {out['top_author_share_fit']:.1%} of fit rows")

# 1) calibration per segment and half: mean pred vs actual rate
print("\nsegment calibration (actual / predicted rate, ratio; AUC inside segment):")
cal = {}
for k, f in F.items():
    for lab, m in (("in", f == 1), ("out", f == 0)):
        row = {}
        for hn, hh in (("h1", h1), ("h2", h2)):
            mm = m[hh]; yy, pp = yv[hh][mm], p[hh][mm]
            row[hn] = dict(share=float(mm.mean()), rate=float(yy.mean()), pred=float(pp.mean()), ratio=float(yy.mean() / pp.mean()),
                           auc=float(A(yy, pp)) if 0 < yy.sum() < len(yy) else None)
        cal[f"{k}={lab}"] = row
        print(f"  {k:10s} {lab:3s} | h1 share {row['h1']['share']:.3f} rate {row['h1']['rate']:.4f} pred {row['h1']['pred']:.4f} ratio {row['h1']['ratio']:.3f}"
              f" auc {row['h1']['auc']:.4f} | h2 share {row['h2']['share']:.3f} rate {row['h2']['rate']:.4f} pred {row['h2']['pred']:.4f} ratio {row['h2']['ratio']:.3f} auc {row['h2']['auc']:.4f}")
out["calibration"] = cal

# 2) offsets: logit' = z + b0 + sum b_k * flag_k (b0 is a global shift, AUC-neutral, fitted so the flags are not biased)
def fit(idx, X):
    def nll(b):
        t = z[idx] + b[0] + X[idx] @ b[1:]; return np.mean(np.logaddexp(0, t) - yv[idx] * t)
    return minimize(nll, np.zeros(X.shape[1] + 1), method="BFGS").x

def judge(name, X):
    b1, b2 = fit(h1, X), fit(h2, X)
    q = z + b1[0] + X @ b1[1:]
    d2 = A(yv[h2], q[h2]) - A(yv[h2], z[h2]); dv = A(yv, q) - A(yv, z)
    blk = [A(yv[b], q[b]) - A(yv[b], z[b]) for b in blocks]
    sign_ok = bool(np.all(np.sign(b1[1:]) == np.sign(b2[1:])))
    qo = z + b2[0] + X @ b2[1:]; oracle = A(yv[h2], qo[h2]) - A(yv[h2], z[h2])   # fitted ON h2: in-sample ceiling, not a result
    r = dict(offsets_h1=[round(float(x), 4) for x in b1[1:]], offsets_h2=[round(float(x), 4) for x in b2[1:]], sign_ok=sign_ok,
             d_h2=float(d2), d_v2=float(dv), h2_blocks_pos=int(sum(x > 0 for x in blk[4:])), blocks_pos=int(sum(x > 0 for x in blk)),
             blocks=[round(float(x), 6) for x in blk], oracle_h2_insample=float(oracle))
    print(f"  {name:28s} offs(h1) {r['offsets_h1']} offs(h2) {r['offsets_h2']} signs {'ok' if sign_ok else 'FLIP'} | dh2 {d2:+.6f}"
          f" dV2 {dv:+.6f} h2 blocks+ {r['h2_blocks_pos']}/4 all {r['blocks_pos']}/8 | h2 in-sample ceiling {oracle:+.6f}")
    return r

print("\noffsets fitted on h1, judged on h2:")
res = {}
for k, f in F.items(): res[k] = judge(k, f[:, None])
res["all3_additive"] = judge("all3_additive", np.column_stack([F[k] for k in F]))
cells = F["top_author"] * 4 + F["seen_user"] * 2 + F["seen_item"]
Xc = np.column_stack([(cells == c).astype(float) for c in range(1, 8)])
res["cells7 (diagnostic)"] = judge("cells7 (diagnostic)", Xc)
out["offsets"] = res
(ROOT / "work/timescreen/results/segment_audit.json").write_text(json.dumps(out, indent=1))
