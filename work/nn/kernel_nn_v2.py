# ShareChat NN v2 — PyTorch residual-MLP + entity embeddings (Kaggle GPU).
#
# ARCHITECTURE (and why):
#   Three input branches, projected and concatenated, then a residual MLP tower:
#     (a) Dense numerics: all ~585 numeric cols, standardized with TRAIN-ONLY
#         mean/std, NaN->0 after standardization, clipped to +-10. feature1
#         (epoch seconds) is rescaled to hours since train start (train stat).
#     (b) Raw pretrained embeddings: feature26-32 (user) + feature40-46 (video)
#         = 448 raw floats, zero-filled nulls, PLUS 14 interaction scalars
#         (dot + cosine per matched pair). The v3 research scan measured raw
#         dims at AUC 0.7771 vs 0.6913 for geometry-only on identical splits —
#         the signal lives in the dims, so the net sees the dims.
#     (c) Entity embeddings: every string column (feature5 user 421k,
#         feature18/24 item 75k, feature23 author 30k, feature6/20/..., 22 cols
#         total) gets a learned embedding, dim scaled by cardinality. Index 0 =
#         missing/unseen, so NaN patterns (e.g. feature19/21 ~50% null) are
#         learnable instead of being imputed away.
#   Why not pure DLRM: DLRM's explicit pairwise dot-product layer pays off when
#   most signal is sparse-field interactions. Here the dense block dominates
#   (585 numerics + 448 pretrained dims that already encode user/video), so a
#   residual MLP over the joint representation (TabM-adjacent, single model for
#   v1 speed) learns the interactions while entity embeddings supply the ID
#   memorization DLRM would get from its sparse tower.
#
# NN v2 CHANGES vs v1 (v1 OOT 0.82738, epoch-1 best then decay = ID memorization):
#   LR 1e-3 -> 3e-4; entity embedding dropout (p=0.10 all cat cols, p=0.30 on the
#   highest-cardinality col); block dropout 0.10 -> 0.15; AdamW wd 1e-4 -> 5e-3;
#   checkpoint averaging over epoch-end weights (SWA-style), averaged model kept
#   when it beats the best single epoch on OOT.
#
# LOSS: BCE (main) + 0.3 * pairwise ranking aux loss (BPR-style).
#   The human explicitly asked for custom/auxiliary losses. The metric is
#   ROC-AUC = P(score(pos) > score(neg)), which BCE only optimizes indirectly.
#   The aux term directly optimizes a smooth version of it: for each positive
#   in a batch, sample 8 in-batch negatives and penalize
#   softplus(-(s_pos - s_neg)). In-batch negatives are other rows' scores —
#   used ONLY inside the training loss on TRAIN rows, never as an input
#   feature, so inference stays strictly row-local. Plain BCE (no pos_weight)
#   keeps probabilities roughly calibrated for later probability-averaging
#   blends with the GBDT line.
#
# VALIDATION: identical tail-OOT split as the GBDT line (feature1 quantile
#   0.8333) so AUCs are directly comparable. Standardization stats for the OOT
#   run are computed on the train part only; for the final full-train run on
#   all of train. Test always uses full-train stats/maps.
#
# COMPLIANCE: no request_id in any form; row-local features only; train-only
#   statistics; no pseudo-labelling; no rank transforms.
import gc, os, time, math
import numpy as np
import pyarrow.parquet as pq
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

# Paths default to Kaggle; the Modal runner (modal_nn_v1.py) overrides via env.
BASE = os.environ.get("SC_BASE", "/kaggle/input/competitions/sharechat")
OUT = os.environ.get("SC_OUT", "/kaggle/working")
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
SEED = 123
torch.manual_seed(SEED); np.random.seed(SEED)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "", flush=True)

schema = pq.read_schema(f"{BASE}/train.parquet")
names = schema.names
DROP = {"request_id", "watched", "feature15", "id"}
list_cols = [n for n in names if str(schema.field(n).type).startswith(("list", "large_list", "fixed_size_list"))]
str_cols = [n for n in names if str(schema.field(n).type) in ("string", "large_string") and n not in DROP]
num_cols = [n for n in names if n not in DROP and n not in list_cols and n not in str_cols]
U = [f"feature{i}" for i in range(26, 33)]
V = [f"feature{i}" for i in range(40, 47)]
print(f"num={len(num_cols)} str={len(str_cols)} list={len(list_cols)}", flush=True)

def emb_matrix(arr_col):
    arr = arr_col.combine_chunks()
    flat = np.asarray(arr.values, dtype=np.float32)
    n = len(arr)
    nulls = arr.is_null().to_numpy(zero_copy_only=False)
    n_valid = int((~nulls).sum())
    mat = np.zeros((n, flat.size // max(n_valid, 1)), dtype=np.float32)
    if n_valid:
        mat[~nulls] = flat.reshape(n_valid, -1)
    return mat

def load_raw(path, is_train, cat_maps=None):
    """Returns dict of raw blocks: num (float32, feature1 in epoch sec),
    emb (float32 448), inter (float32 14), cats (int32 codes+1), y, f1sec."""
    keep = list(dict.fromkeys(num_cols + str_cols + list_cols + (["watched"] if is_train else [])))
    t = pq.read_table(path, columns=keep)
    n = t.num_rows
    num = np.empty((n, len(num_cols)), dtype=np.float32)
    f1sec = None
    for j, c in enumerate(num_cols):
        col = t.column(c)
        if c == "feature1":
            f1sec = (col.cast("int64").to_numpy(zero_copy_only=False) // 1000).astype(np.float64)
            num[:, j] = f1sec.astype(np.float32)
        else:
            a = col.to_numpy(zero_copy_only=False)
            num[:, j] = a.astype(np.float32, copy=False) if a.dtype != np.float32 else a
    cats = np.empty((n, len(str_cols)), dtype=np.int32)
    building = cat_maps is None
    if building:
        cat_maps = {}
    for j, c in enumerate(str_cols):
        vals = t.column(c).to_pandas()
        if building:
            codes, uniques = pd.factorize(vals, sort=True)
            cat_maps[c] = uniques
        else:
            codes = pd.Categorical(vals, categories=cat_maps[c]).codes
        cats[:, j] = (codes + 1).astype(np.int32)
    emb_blocks, inter = [], []
    for u, v in zip(U, V):
        um, vm = emb_matrix(t.column(u)), emb_matrix(t.column(v))
        emb_blocks += [um, vm]
        dot = np.einsum("ij,ij->i", um, vm)
        nu = np.linalg.norm(um, axis=1); nv = np.linalg.norm(vm, axis=1)
        inter += [dot, dot / (nu * nv + 1e-6)]
    emb = np.concatenate(emb_blocks, axis=1).astype(np.float32)
    inter = np.stack(inter, axis=1).astype(np.float32)
    y = None
    if is_train:
        y = t.column("watched").to_numpy(zero_copy_only=False).astype(np.float32)
    del t; gc.collect()
    return dict(num=num, emb=emb, inter=inter, cats=cats, y=y, f1sec=f1sec), cat_maps

print("loading train...", flush=True)
tr, cat_maps = load_raw(f"{BASE}/train.parquet", True)
print("train rows", len(tr["y"]), f"{time.time()-t0:.0f}s", flush=True)
cards = [int(tr["cats"][:, j].max()) + 1 for j in range(len(str_cols))]
print("cat cardinalities:", dict(zip(str_cols, cards)), flush=True)

F1J = num_cols.index("feature1")
T0SEC = float(tr["f1sec"].min())

def standardize(raw, fit_mask=None):
    """Standardize num+inter in place using stats from fit rows (train-only).
    feature1 col -> hours since train start. emb dims standardized too."""
    num = raw["num"].copy()
    num[:, F1J] = ((raw["f1sec"] - T0SEC) / 3600.0).astype(np.float32)
    X = np.concatenate([num, raw["inter"]], axis=1)
    E = raw["emb"]
    if fit_mask is None:
        mu = np.nanmean(X, axis=0); sd = np.nanstd(X, axis=0)
        emu = np.nanmean(E, axis=0); esd = np.nanstd(E, axis=0)
    else:
        mu = np.nanmean(X[fit_mask], axis=0); sd = np.nanstd(X[fit_mask], axis=0)
        emu = np.nanmean(E[fit_mask], axis=0); esd = np.nanstd(E[fit_mask], axis=0)
    sd = np.where((sd < 1e-6) | ~np.isfinite(sd), 1.0, sd)
    esd = np.where((esd < 1e-6) | ~np.isfinite(esd), 1.0, esd)
    mu = np.where(np.isfinite(mu), mu, 0.0); emu = np.where(np.isfinite(emu), emu, 0.0)
    Xs = np.clip((np.nan_to_num(X, nan=0.0) - mu) / sd, -10, 10).astype(np.float32)
    Xs = np.where(np.isnan(X), 0.0, Xs).astype(np.float32)
    Es = np.clip((np.nan_to_num(E, nan=0.0) - emu) / esd, -10, 10).astype(np.float32)
    return Xs, Es, (mu, sd, emu, esd)

def apply_stats(raw, stats):
    mu, sd, emu, esd = stats
    num = raw["num"].copy()
    num[:, F1J] = ((raw["f1sec"] - T0SEC) / 3600.0).astype(np.float32)
    X = np.concatenate([num, raw["inter"]], axis=1)
    Xs = np.clip((np.nan_to_num(X, nan=0.0) - mu) / sd, -10, 10).astype(np.float32)
    Xs = np.where(np.isnan(X), 0.0, Xs).astype(np.float32)
    Es = np.clip((np.nan_to_num(raw["emb"], nan=0.0) - emu) / esd, -10, 10).astype(np.float32)
    return Xs, Es

def emb_dim(card):
    if card <= 3: return 2
    if card <= 20: return 6
    if card <= 200: return 12
    if card <= 5000: return 16
    if card <= 40000: return 24
    return 32

class Net(nn.Module):
    def __init__(self, n_num, n_emb, cards):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c, emb_dim(c), padding_idx=0) for c in cards])
        for e in self.embs:
            nn.init.normal_(e.weight, std=0.05)
            with torch.no_grad(): e.weight[0].zero_()
        cat_dim = sum(emb_dim(c) for c in cards)
        self.num_proj = nn.Sequential(nn.Linear(n_num, 256), nn.GELU())
        self.emb_proj = nn.Sequential(nn.Linear(n_emb, 256), nn.GELU())
        self.cat_proj = nn.Sequential(nn.Linear(cat_dim, 128), nn.GELU())
        W = 640
        self.inp = nn.Linear(256 + 256 + 128, W)
        self.blocks = nn.ModuleList([nn.Sequential(
            nn.LayerNorm(W), nn.Linear(W, W), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(W, W)) for _ in range(3)])
        self.head = nn.Sequential(nn.LayerNorm(W), nn.Linear(W, 1))
    def forward(self, xn, xe, xc):
        parts = [self.num_proj(xn), self.emb_proj(xe),
                 self.cat_proj(torch.cat([e(xc[:, j]) for j, e in enumerate(self.embs)], dim=1))]
        h = self.inp(torch.cat(parts, dim=1))
        for b in self.blocks:
            h = h + b(h)
        return self.head(h).squeeze(1)

def rank_loss(logits, y, k=8):
    pos = logits[y > 0.5]; neg = logits[y < 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return logits.new_zeros(())
    idx = torch.randint(0, len(neg), (len(pos), k), device=logits.device)
    return F.softplus(-(pos.unsqueeze(1) - neg[idx])).mean()

BATCH = 4096
def run_train(Xn, Xe, Xc, y, Xn_va=None, Xe_va=None, Xc_va=None, y_va=None,
              max_epochs=12, patience=3):
    tn = torch.from_numpy(Xn); te = torch.from_numpy(Xe)
    tc = torch.from_numpy(Xc.astype(np.int64)); ty = torch.from_numpy(y)
    model = Net(Xn.shape[1], Xe.shape[1], cards).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=5e-3)
    steps_per_epoch = math.ceil(len(y) / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=3e-4, total_steps=steps_per_epoch * max_epochs, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEV == "cuda"))
    best_auc, best_epoch, bad = -1.0, max_epochs, 0
    # NN v2: checkpoint averaging (SWA-style) - running average of epoch-end weights
    avg_state, avg_n = None, 0
    # entity-dropout rates per cat col: heaviest on the highest-cardinality col
    cat_p = np.full(tc.shape[1], 0.10, dtype=np.float32)
    j_user = int(np.argmax(cards))
    cat_p[j_user] = 0.30
    cat_p = torch.from_numpy(cat_p)
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(y))
        for i in range(0, len(y), BATCH):
            idx = perm[i:i + BATCH]
            xb_n, xb_e, xb_c, yb = tn[idx].to(DEV), te[idx].to(DEV), tc[idx].to(DEV), ty[idx].to(DEV)
            # entity embedding dropout: randomly map codes to 0 (unseen) so the
            # net cannot memorize IDs (v1 epoch-1 overfit fix)
            keep = (torch.rand_like(xb_c, dtype=torch.float32) > cat_p.to(DEV)).long()
            xb_c = xb_c * keep
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEV == "cuda")):
                logits = model(xb_n, xb_e, xb_c)
                loss = F.binary_cross_entropy_with_logits(logits, yb) \
                    + 0.3 * rank_loss(logits.float(), yb)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            sched.step()
        # update checkpoint average with this epoch's weights
        sd = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
        if avg_state is None:
            avg_state = sd
        else:
            for k in avg_state: avg_state[k] += sd[k]
        avg_n += 1
        if Xn_va is not None:
            pv = predict(model, Xn_va, Xe_va, Xc_va)
            auc = roc_auc_score(y_va, pv)
            print(f"epoch {ep+1} OOT AUC {auc:.5f} ({time.time()-t0:.0f}s)", flush=True)
            if auc > best_auc:
                best_auc, best_epoch, bad = auc, ep + 1, 0
            else:
                bad += 1
                if bad >= patience:
                    print("early stop", flush=True); break
        else:
            print(f"epoch {ep+1} done ({time.time()-t0:.0f}s)", flush=True)
    # evaluate the checkpoint-averaged model; keep whichever is better on OOT
    if avg_state is not None and avg_n > 1:
        avg_model = Net(Xn.shape[1], Xe.shape[1], cards).to(DEV)
        avg_sd = {k: (v / avg_n).to(model.state_dict()[k].dtype) for k, v in avg_state.items()}
        avg_model.load_state_dict(avg_sd)
        if Xn_va is not None:
            swa_auc = roc_auc_score(y_va, predict(avg_model, Xn_va, Xe_va, Xc_va))
            print(f"checkpoint-averaged OOT AUC {swa_auc:.5f} over {avg_n} epochs", flush=True)
            if swa_auc > best_auc:
                print("using checkpoint-averaged model", flush=True)
                return avg_model, swa_auc, best_epoch
        else:
            print(f"using checkpoint-averaged model ({avg_n} epochs)", flush=True)
            return avg_model, best_auc, best_epoch
    return model, best_auc, best_epoch

@torch.no_grad()
def predict(model, Xn, Xe, Xc):
    model.eval()
    outs = []
    tn = torch.from_numpy(Xn); te = torch.from_numpy(Xe); tc = torch.from_numpy(Xc.astype(np.int64))
    for i in range(0, len(Xn), 8192):
        outs.append(torch.sigmoid(model(tn[i:i+8192].to(DEV), te[i:i+8192].to(DEV),
                                        tc[i:i+8192].to(DEV))).float().cpu().numpy())
    return np.concatenate(outs)

# ---- OOT run ----
cut = np.quantile(tr["f1sec"], 0.8333)
tr_idx = tr["f1sec"] <= cut; va_idx = ~tr_idx
print(f"split train={tr_idx.sum()} valid={va_idx.sum()}", flush=True)
Xn, Xe, stats_oot = standardize(tr, fit_mask=tr_idx)
model, oot_auc, best_ep = run_train(
    Xn[tr_idx], Xe[tr_idx], tr["cats"][tr_idx], tr["y"][tr_idx],
    Xn[va_idx], Xe[va_idx], tr["cats"][va_idx], tr["y"][va_idx])
print(f"OOF-OOT AUC nn_v2: {oot_auc:.5f} best_epoch={best_ep}", flush=True)
del model, Xn, Xe; gc.collect(); torch.cuda.empty_cache()

# ---- Full-train run ----
Xn, Xe, stats_full = standardize(tr)
model, _, _ = run_train(Xn, Xe, tr["cats"], tr["y"], max_epochs=max(2, best_ep), patience=99)
del Xn, Xe, tr; gc.collect()

print("loading test...", flush=True)
te_raw, _ = load_raw(f"{BASE}/test.parquet", False, cat_maps=cat_maps)
Xn_t, Xe_t = apply_stats(te_raw, stats_full)
pred = np.clip(predict(model, Xn_t, Xe_t, te_raw["cats"]), 0.001, 0.999)
sub = pd.read_csv(f"{BASE}/sample_submission.csv")
assert len(sub) == len(pred), (len(sub), len(pred))
sub["watched"] = pred
sub.to_csv(f"{OUT}/submission.csv", index=False)
with open(f"{OUT}/nn_v2_metrics.txt", "w") as f:
    f.write(f"OOF-OOT AUC nn_v2: {oot_auc:.5f}\nbest_epoch={best_ep}\n")
    f.write("arch: residual MLP 640x3 + entity embeddings + raw 448 emb dims\n")
    f.write("loss: BCE + 0.3 * pairwise ranking (BPR) aux\n")
    f.write(f"pred mean={pred.mean():.4f} std={pred.std():.4f} min={pred.min():.4f} max={pred.max():.4f}\n")
print(f"DONE nn_v2 OOT AUC={oot_auc:.5f} pred mean={pred.mean():.4f} std={pred.std():.4f} elapsed={time.time()-t0:.0f}s", flush=True)
