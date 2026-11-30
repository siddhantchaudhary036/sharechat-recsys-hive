"""Label-free relative-affinity features (Sam's report idea 3). CPU, no labels used except to RANK the 49 latent sums on
fit rows [0, 1.15M) (a train-only choice, never V2/test).
For the top-5 latent sums s (de-dup |rho| <= .95):
  z_item_k  = (s - mu_item) / sd_item   item moments shrunk toward the author's (m=5), author toward global (m=20)
  d_item_k  = s - mu_item
  z_auth_k  = (s - mu_author) / sd_author
  + log1p(item rows), log1p(author rows)                                 -> 17 columns
Point in time: history = train rows only, in time order.
  mode "v2"  : rows [0, 1.15M) see rows older than t - 4h; V2 rows [1.15M, N) see the fit window [0, 1.15M)
  mode "full": every train row sees rows older than t - 4h (full refit)
  test       : all train rows
Optional DropoutNet: item history hidden (n_item = 0 -> author fallback) on a random 16% of the TRAINING-target rows.
Writes out/affinity/aff_{v2,full,v2drop,fulldrop}_train.npy (1,537,638 x 17), aff_test.npy, aff_names.json.
  python work/affinity/build_aff.py
"""
import json, time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score as A

ROOT = Path(__file__).resolve().parents[2]; O = ROOT / "out/affinity"; O.mkdir(parents=True, exist_ok=True)
S, N = 1_150_000, 1_537_638; LAG = 4 * 3600 * 1000
names = json.load(open(ROOT / "out/fe_hunt/full/names.json")); ix = {n: i for i, n in enumerate(names)}
lat = [n for n in names if n.startswith("latent_")]; assert len(lat) == 49
X = np.load(ROOT / "out/fe_hunt/full/X_train.npy", mmap_mode="r"); Xt = np.load(ROOT / "out/fe_hunt/full/X_test.npy", mmap_mode="r")
y = np.load(ROOT / "out/sid/y.npy"); tms = np.load(ROOT / "out/sid/tr_tms.npy")
STR = json.load(open(ROOT / "out/sid/eda_artifacts.json"))["STR_COLS"]
Cd = np.load(ROOT / "out/sid/tr_codes.npy", mmap_mode="r"); Ct = np.load(ROOT / "out/sid/te_codes_full.npy", mmap_mode="r")
item, auth = np.asarray(Cd[:, STR.index("feature18")]).astype(np.int64), np.asarray(Cd[:, STR.index("feature23")]).astype(np.int64)
titem, tauth = np.asarray(Ct[:, STR.index("feature18")]).astype(np.int64), np.asarray(Ct[:, STR.index("feature23")]).astype(np.int64)
assert np.all(np.diff(tms) >= 0)

def cols(M, idx, chunk=200_000):
    return np.concatenate([np.asarray(M[i:i + chunk])[:, idx] for i in range(0, len(M), chunk)]).astype(np.float64)

t0 = time.time(); L = cols(X, [ix[n] for n in lat]); print(f"latent cols loaded {time.time() - t0:.0f}s", flush=True)
rng = np.random.default_rng(0); samp = np.sort(rng.choice(S, 300_000, replace=False))
Lf = np.where(np.isnan(L[samp]), np.nanmedian(L[samp], 0), L[samp])
auc = np.array([A(y[samp], Lf[:, j]) for j in range(49)]); order = np.argsort(-np.abs(auc - 0.5)); top = []
for j in order:
    if all(abs(np.corrcoef(Lf[:, j], Lf[:, k])[0, 1]) <= 0.95 for k in top): top.append(j)
    if len(top) == 5: break
print("top5", [(lat[j], round(float(auc[j]), 4)) for j in top], flush=True)
Ls = L[:, top]; del L
Lt = cols(Xt, [ix[lat[j]] for j in top])


class Hist:
    """Prefix moments of s per key over history rows [0, k) (rows in time order)."""
    def __init__(self, key, V):
        self.o = np.argsort(key, kind="stable"); self.K = key[self.o] * (N + 1) + self.o   # sorted composite (key, row)
        Vs = V[self.o]; W = ~np.isnan(Vs); Vs = np.nan_to_num(Vs); z = np.zeros((1, V.shape[1]))   # NaN s: not counted
        self.cw = np.vstack([z, np.cumsum(W, 0)]); self.c1 = np.vstack([z, np.cumsum(Vs, 0)]); self.c2 = np.vstack([z, np.cumsum(Vs ** 2, 0)])

    def query(self, qkey, k):
        lo = np.searchsorted(self.K, qkey * (N + 1)); hi = np.searchsorted(self.K, qkey * (N + 1) + k)
        return (hi - lo).astype(np.float64), self.cw[hi] - self.cw[lo], self.c1[hi] - self.c1[lo], self.c2[hi] - self.c2[lo]


hi_, ha_ = Hist(item, Ls), Hist(auth, Ls)
_W = ~np.isnan(Ls); _V = np.nan_to_num(Ls); _z = np.zeros((1, 5))
gcw, gc1, gc2 = (np.vstack([_z, np.cumsum(a, 0)]) for a in (_W, _V, _V ** 2))


def feats(s, qi, qa, k, hide_item=None):
    k = np.asarray(k); n_g = gcw[k]
    g1, g2 = gc1[k], gc2[k]; mu_g = g1 / np.maximum(n_g, 1); var_g = np.maximum(g2 / np.maximum(n_g, 1) - mu_g ** 2, 1e-6)
    na, na_, a1, a2 = ha_.query(qa, k); ni, ni_, i1, i2 = hi_.query(qi, k)
    if hide_item is not None: ni[hide_item] = 0; ni_[hide_item] = 0; i1[hide_item] = 0; i2[hide_item] = 0
    mu_a = (a1 + 20 * mu_g) / (na_ + 20); var_a = (a2 + 20 * (var_g + mu_g ** 2)) / (na_ + 20) - mu_a ** 2
    mu_i = (i1 + 5 * mu_a) / (ni_ + 5); var_i = (i2 + 5 * (var_a + mu_a ** 2)) / (ni_ + 5) - mu_i ** 2
    sd_a, sd_i = np.sqrt(np.maximum(var_a, 1e-6)), np.sqrt(np.maximum(var_i, 1e-6))
    z_i, d_i, z_a = (s - mu_i) / sd_i, s - mu_i, (s - mu_a) / sd_a
    nogl = k == 0
    out = np.column_stack([z_i, d_i, z_a, np.log1p(ni), np.log1p(na)]).astype(np.float32); out[nogl] = np.nan
    return out


fn = [f"aff_{p}_{lat[j][7:]}" for p in ("zitem", "ditem", "zauth") for j in top] + ["aff_log_nitem", "aff_log_nauth"]
klag = np.searchsorted(tms, tms - LAG, side="left")            # rows strictly older than t - 4h
kv2 = np.where(np.arange(N) < S, klag, S)
drop = np.random.default_rng(16).random(N) < 0.16
for tag, k, hide in (("v2", kv2, None), ("full", klag, None), ("v2drop", kv2, drop & (np.arange(N) < S)), ("fulldrop", klag, drop)):
    t0 = time.time(); F = feats(Ls, item, auth, k, hide); np.save(O / f"aff_{tag}_train.npy", F)
    print(tag, F.shape, f"nan {np.isnan(F[:, 0]).mean():.3f}", f"{time.time() - t0:.0f}s", flush=True)
Ft = feats(Lt, titem, tauth, np.full(len(Lt), N)); np.save(O / "aff_test.npy", Ft)
(O / "aff_names.json").write_text(json.dumps(dict(names=fn, top=[lat[j] for j in top], auc_fit=[float(auc[j]) for j in top])))
# quick sanity: share of unseen items (V2 vs test) and univariate AUCs of the new columns on V2
Fv = np.load(O / "aff_v2_train.npy")[S:]
print("unseen item: V2 %.3f  test %.3f" % ((Fv[:, -2] == 0).mean(), (Ft[:, -2] == 0).mean()))
for j, n in enumerate(fn): print(f"  {n:28s} V2 auc {A(y[S:], np.nan_to_num(Fv[:, j], nan=-9)):.4f}")
