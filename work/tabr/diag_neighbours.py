"""Research item 1 diagnostic (free, CPU): does the fixed TabR's training context differ from its eval context?

Uses the V2 fold model (seed 0, epoch 5, bruno tabr2/A3/V2) and its exact input columns / edges. Bank = all fit rows
[0, 1.15M). For 3000 random fit-window queries (self excluded, as in training) and 3000 V2 valid queries, take the
top-50 neighbours over the full bank and report: share of neighbours with the same user / author / item, median time gap
|t_query - t_neighbour| in hours, and the attention-free neighbour label mean vs the query label (how "easy" context is).
"""
import json, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "work/tabr"), str(ROOT / "work/transformer")]
import tabr_local as T
from tf_data import _engineered, EPOCH_COLS
torch.set_num_threads(8)
F = 1_150_000; K = 50; NQ = 3000
S = ROOT / "out/sid"; M = ROOT / "out/tabr/v2model"
meta = json.load(open(M / "meta.json")); names = meta["names"]
NUM = json.load(open(S / "eda_artifacts.json"))["NUM_COLS"]; col = {c: j for j, c in enumerate(NUM)}
keep = [j for j, c in enumerate(NUM) if c not in EPOCH_COLS]
Xn_all = np.load(S / "tr_num.npy", mmap_mode="r"); E_all = np.load(S / "tr_emb.npy", mmap_mode="r")
T_all = np.load(S / "tr_tms.npy", mmap_mode="r"); y = np.load(S / "y.npy"); N = len(y)


def assemble(sl):
    Xn = np.asarray(Xn_all[sl]); E = np.asarray(E_all[sl]); now = np.asarray(T_all[sl]).astype(np.float64) / 1000.0

    def ep(c):
        v = Xn[:, col[c]].astype(np.float64); return np.where(v > 1e11, v / 1000.0, v)
    e57, e58, e59 = ep("feature57"), ep("feature58"), ep("feature59")
    Tt = np.column_stack([(now - e57) / 86400, (now - e58) / 86400, (now - e59) / 86400, e58 - e59]).astype(np.float32)
    G, gn = _engineered(Xn, E, col)
    allnames = [NUM[j] for j in keep] + ["age57_d", "age58_d", "age59_d", "d58_59_s"] + gn
    X = np.hstack([Xn[:, keep], Tt, G]).astype(np.float32)
    idx = {n: i for i, n in enumerate(allnames)}
    return X[:, [idx[n] for n in names]]


cfg = {**T.BASE, **dict(enc="ple", arch="muse", k=K, emb_dim=64, hidden=256, d_ple=8, dropout=0.1)}
inp = T.Inputs(cfg, np.load(M / "edges.npy"), np.load(M / "miss_idx.npy"), len(names))
model = T.MuseTabR(cfg, inp); model.load_state_dict(torch.load(M / "s0_ep5_model.pt", map_location="cpu")); model.eval()

Z = np.empty((F, 64), np.float32)
with torch.no_grad():
    for s in range(0, F, 50_000):
        X = torch.from_numpy(assemble(slice(s, min(F, s + 50_000))))
        Z[s:s + len(X)] = torch.cat([model.key(X[i:i + 4096], X[i:i + 4096]) for i in range(0, len(X), 4096)]).numpy()
        print("embedded", s + len(X), flush=True)
Zt = torch.from_numpy(Z); sq = (Zt ** 2).sum(1)
rng = np.random.default_rng(0)
q_tr = np.sort(rng.choice(F, NQ, replace=False)); q_va = np.sort(rng.choice(np.arange(F, N), NQ, replace=False))
STR = json.load(open(S / "eda_artifacts.json"))["STR_COLS"]; C = np.load(S / "tr_codes.npy", mmap_mode="r")
keys = {k: np.asarray(C[:, STR.index(c)]) for k, c in [("user", "feature5"), ("author", "feature23"), ("item", "feature18")]}
tms = np.asarray(T_all).astype(np.float64) / 3.6e6                       # hours
out = {}
for name, q in [("train_queries", q_tr), ("valid_queries", q_va)]:
    with torch.no_grad():
        zq = torch.cat([model.key(torch.from_numpy(assemble(q[i:i + 500])), torch.from_numpy(assemble(q[i:i + 500])))
                        for i in range(0, len(q), 500)])
        nbs = []
        for i in range(0, len(q), 200):                                   # float32 search in query chunks
            d2 = sq.unsqueeze(0) - 2 * (zq[i:i + 200] @ Zt.T)
            if name == "train_queries":
                d2[torch.arange(len(d2)), torch.from_numpy(q[i:i + 200])] = float("inf")
            nbs.append(torch.topk(d2, K, largest=False).indices)
        nb = torch.cat(nbs).numpy()
    r = {}
    for k, v in keys.items():
        same = (v[nb] == v[q][:, None]) & (v[q][:, None] >= 0)
        r[f"same_{k}_share"] = float(same.mean()); r[f"any_same_{k}"] = float(same.any(1).mean())
    gap = np.abs(tms[q][:, None] - tms[nb]); r["median_gap_h"] = float(np.median(gap)); r["share_gap_lt_1h"] = float((gap < 1).mean())
    r["future_neighbour_share"] = float((nb > q[:, None]).mean())
    nm = y[nb].mean(1); r["nbr_label_mean_pos"] = float(nm[y[q] == 1].mean()); r["nbr_label_mean_neg"] = float(nm[y[q] == 0].mean())
    out[name] = r
    print(name, {k: round(v, 4) for k, v in r.items()}, flush=True)
json.dump(out, open(ROOT / "work/tabr/results/diag_neighbours.json", "w"), indent=1)
