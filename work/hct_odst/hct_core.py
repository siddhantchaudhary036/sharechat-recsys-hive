"""CIBMTR-HCT 11th-place NN (Siddhant's research/final-11th-place-submission.ipynb, cells 1-3), ported as close to
verbatim as the task allows, on the V2 fold: fit rows [0, F=1.15M), valid rows [F, N). Modal-free core (GPU on Modal,
CPU for the local smoke test).

Verbatim (from the notebook):
  * features: categorical = object/ID columns + every column with 2 < nunique < 25 (get_feature_types), label-encoded,
    the rest numeric -> SimpleImputer(mean, add_indicator=True) -> StandardScaler (preprocess_data)
  * network: CatEmbeddings(emb 16 per column -> concat -> Linear -> GELU -> Linear to 112) ++ numerics -> Dropout ->
    ODST(in, 56 trees, depth 6) -> BatchNorm1d -> Dropout -> Linear(56, 1); xavier_normal on NN Linear layers
  * aux_cls head on the 56-d hidden state: Linear(56, 18) -> GELU -> Linear(18, 1), MSE, weight 0.2655
  * loss = all-pairs margin hinge (margin 0.2588) + 0.1 x std of the per-group losses (+ aux)
  * Adam(lr 0.06465, weight_decay 2.77e-4), CosineAnnealingLR(T_max 45, eta_min 6e-3) per epoch, batch 2048, shuffle,
    SWA (swa_lrs 1e-5, start epoch 45, 15 annealing epochs) of 60 epochs, seed 50; no early stopping, final SWA weights.
Forced by the task (binary label, no censoring, no time target, global AUC):
  * pairs = (positive, negative) pairs only; with a 0/1 label the notebook's sign rule would order tied pairs at random
  * aux target = the label (there is no second target like log efs_time); aux mask = all rows (no censoring)
  * the "race" groups = 6 equal time bands of the fit window (row ids are time-ordered)
  * 12 epochs instead of 60 (1.15M rows = 562 batches per epoch vs ~11 in HCT); cosine T_max and SWA start/annealing
    keep the notebook's proportions (45/60, 15/60) -> T_max 9, SWA from epoch 9, 3 annealing epochs
  * one model on the full fit window instead of a 5-fold average (V2 = one fit, blend-ready valid preds)
Arm B = the same network and schedule trained with plain BCE (no pairs, no group std, no aux) to separate network vs loss.
"""
import os, json, time, math
import numpy as np

HP = dict(embedding_dim=16, projection_dim=112, hidden_dim=56, lr=0.06464861983337984, dropout=0.05463240181423116,
          aux_weight=0.26545778308743806, margin=0.2588153271003354, weight_decay=0.0002773544957610778)
SCHED = dict(epochs=12, t_max=9, eta_min=6e-3, swa_start=9, swa_anneal=3, swa_lr=1e-5, batch=2048, seed=50, bands=6)


# ---------------------------------------------------------------- feature spec (fit rows only), built once locally
def build_spec(root, out_path, chunk=200_000):
    """get_feature_types + SimpleImputer(mean, add_indicator) + StandardScaler statistics on the fit rows."""
    meta = json.load(open(f"{root}/v2/meta.json")); F = meta["F"]
    X = np.load(f"{root}/v2/X.npy", mmap_mode="r"); d = X.shape[1]
    few = {j: set() for j in range(d)}                      # columns still possibly categorical (<25 unique values)
    s1 = np.zeros(d); s2 = np.zeros(d); cnt = np.zeros(d)
    t0 = time.time()
    for lo in range(0, F, chunk):
        A = np.asarray(X[lo:min(F, lo + chunk)], dtype=np.float64); ok = ~np.isnan(A)
        Z = np.where(ok, A, 0.0); s1 += Z.sum(0); s2 += (Z * Z).sum(0); cnt += ok.sum(0)
        for j in list(few):
            u = np.unique(A[ok[:, j], j])
            if len(u) >= 25: del few[j]; continue
            few[j].update(u.tolist())
            if len(few[j]) >= 25: del few[j]
        print(f"  spec rows {lo + len(A):,}/{F:,} {time.time() - t0:.0f}s, low-card candidates {len(few)}", flush=True)
    nun = {j: len(v) for j, v in few.items()}
    cat_x = sorted(j for j, n in nun.items() if 2 < n < 25)                  # notebook rule: 2 < nunique < 25
    num_x = [j for j in range(d) if j not in set(cat_x)]
    mean = np.divide(s1, cnt, out=np.zeros(d), where=cnt > 0)
    # StandardScaler on the mean-imputed column: filled cells sit at the mean, so var = sum over observed / F
    var = np.maximum(s2 - cnt * mean ** 2, 0) / F
    nan_frac = 1 - cnt / F
    ind_x = [j for j in num_x if nan_frac[j] > 0]                           # add_indicator: columns with NaN in fit
    p = nan_frac[ind_x]
    sc = lambda v: np.where(v > 0, np.sqrt(v), 1.0)                         # sklearn: zero variance -> scale 1
    levels = [np.array(sorted(few[j]), np.float64) for j in cat_x]
    np.savez(out_path, num_x=np.array(num_x), num_mean=mean[num_x], num_scale=sc(var[num_x]),
             ind_x=np.array(ind_x, dtype=np.int64), ind_mean=p, ind_scale=sc(p * (1 - p)),
             cat_x=np.array(cat_x, dtype=np.int64), lev_off=np.cumsum([0] + [len(l) for l in levels]),
             lev=np.concatenate(levels) if levels else np.zeros(0))
    print(f"spec: {len(num_x)} numeric + {len(ind_x)} NaN indicators, {len(cat_x)} low-card numeric -> categorical, "
          f"+ {len(meta['cat_names'])} ID categoricals; {time.time() - t0:.0f}s", flush=True)


def transform(root, spec_path, rows, chunk=100_000):
    """Apply the spec to X/C rows -> (Xnum float32 [n, num+ind], Xcat int32 [n, k], cardinalities)."""
    meta = json.load(open(f"{root}/v2/meta.json")); S = np.load(spec_path)
    X = np.load(f"{root}/v2/X.npy", mmap_mode="r"); C = np.load(f"{root}/v2/C.npy", mmap_mode="r")
    num_x, ind_x, cat_x = S["num_x"], S["ind_x"], S["cat_x"]
    n = len(rows); dn = len(num_x) + len(ind_x); k = len(cat_x) + C.shape[1]
    Xn = np.empty((n, dn), np.float32); Xc = np.empty((n, k), np.int32)
    lev = [S["lev"][S["lev_off"][i]:S["lev_off"][i + 1]] for i in range(len(cat_x))]
    for lo in range(0, n, chunk):
        r = rows[lo:lo + chunk]
        A = np.asarray(X[r[0]:r[-1] + 1] if np.all(np.diff(r) == 1) else X[r], dtype=np.float64)
        B = A[:, num_x]; miss = np.isnan(B)
        B = np.where(miss, S["num_mean"], B)
        Xn[lo:lo + len(r), :len(num_x)] = (B - S["num_mean"]) / S["num_scale"]
        I = np.isnan(A[:, ind_x]).astype(np.float64)
        Xn[lo:lo + len(r), len(num_x):] = (I - S["ind_mean"]) / S["ind_scale"]
        for i, j in enumerate(cat_x):                       # LabelEncoder: level index + 1; NaN / unseen -> 0
            v = A[:, j]; pos = np.searchsorted(lev[i], v); pos = np.minimum(pos, len(lev[i]) - 1)
            Xc[lo:lo + len(r), i] = np.where(lev[i][pos] == v, pos + 1, 0)
        Xc[lo:lo + len(r), len(cat_x):] = np.asarray(C[r[0]:r[-1] + 1] if np.all(np.diff(r) == 1) else C[r])
    card = [len(l) + 1 for l in lev] + [meta["cat_levels"][c] for c in meta["cat_names"]]
    assert np.isfinite(Xn).all()
    return Xn, Xc, card


# ---------------------------------------------------------------- the notebook's network (cell 2), verbatim
def make_modules():
    import torch
    from torch import nn
    from odst_vendored import ODST

    class CatEmbeddings(nn.Module):
        def __init__(self, projection_dim, categorical_cardinality, embedding_dim):
            super(CatEmbeddings, self).__init__()
            self.embeddings = nn.ModuleList([nn.Embedding(cardinality, embedding_dim) for cardinality in categorical_cardinality])
            self.projection = nn.Sequential(
                nn.Linear(embedding_dim * len(categorical_cardinality), projection_dim),
                nn.GELU(),
                nn.Linear(projection_dim, projection_dim))

        def forward(self, x_cat):
            x_cat = [embedding(x_cat[:, i]) for i, embedding in enumerate(self.embeddings)]
            x_cat = torch.cat(x_cat, dim=1)
            return self.projection(x_cat)

    class NN(nn.Module):
        def __init__(self, continuous_dim, categorical_cardinality, embedding_dim, projection_dim, hidden_dim, dropout=0):
            super(NN, self).__init__()
            self.embeddings = CatEmbeddings(projection_dim, categorical_cardinality, embedding_dim)
            self.mlp = nn.Sequential(
                ODST(projection_dim + continuous_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(dropout))
            self.out = nn.Linear(hidden_dim, 1)
            self.dropout = nn.Dropout(dropout)
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_normal_(m.weight)
                    nn.init.zeros_(m.bias)

        def forward(self, x_cat, x_cont):
            x = self.embeddings(x_cat)
            x = torch.cat([x, x_cont], dim=1)
            x = self.dropout(x)
            x = self.mlp(x)
            return self.out(x), x

    class Lit(nn.Module):                                  # LitNN's parameters: model + aux_cls
        def __init__(self, continuous_dim, card, hp):
            super().__init__()
            self.model = NN(continuous_dim, card, hp["embedding_dim"], hp["projection_dim"], hp["hidden_dim"], hp["dropout"])
            self.aux_cls = nn.Sequential(nn.Linear(hp["hidden_dim"], hp["hidden_dim"] // 3), nn.GELU(),
                                         nn.Linear(hp["hidden_dim"] // 3, 1))

        def forward(self, x_cat, x_cont):
            x, emb = self.model(x_cat, x_cont)
            return x.squeeze(1), emb

    return Lit


def calc_loss(y, y_hat, margin):
    """Notebook calc_loss restricted to comparable pairs: every (positive, negative) pair in the batch, margin hinge,
    mean over pairs (double precision as in the notebook). Returns None when the batch has no such pair."""
    import torch
    pos, neg = y_hat[y == 1], y_hat[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    return torch.relu(-(pos[:, None] - neg[None, :]) + margin).double().mean()


def group_std(y, y_hat, g, margin):
    """Notebook get_race_losses: sqrt(mean((L_g - mean L)^2)) over groups present in the batch."""
    import torch
    L = [l for gg in torch.unique(g) if (l := calc_loss(y[g == gg], y_hat[g == gg], margin)) is not None]
    if len(L) < 2:
        return torch.zeros((), dtype=torch.float64, device=y_hat.device)
    m = sum(L) / len(L)
    return torch.sqrt(sum((r - m) ** 2 for r in L) / len(L))


# ---------------------------------------------------------------- training (Lightning loop of cell 3, written out)
def predict(net, Xn, Xc, bs=8192):         # ODST bin_matches is [bs, 56, 6, 64] floats: 8192 rows = 0.7 GB
    import torch
    net.eval(); out = []
    with torch.no_grad():
        for lo in range(0, len(Xn), bs):
            out.append(net(Xc[lo:lo + bs].long(), Xn[lo:lo + bs])[0].float().cpu())
    return torch.cat(out).numpy()


def _avg_model(net):
    """Lightning SWA's running mean, p_avg + (p - p_avg) / (n + 1), on float tensors only. ODST's uint8
    `_is_initialized_tensor` is a Parameter, and torch's default CUDA foreach averaging refuses integer tensors."""
    from torch.optim.swa_utils import AveragedModel
    return AveragedModel(net, avg_fn=lambda a, p, n: a + (p - a) / (n + 1) if a.is_floating_point() else p)


def train_arm(arm, D, out, device, sched=None, commit=lambda: None, log=print):
    import random, torch
    from torch import nn
    from torch.optim.swa_utils import AveragedModel, SWALR
    from sklearn.metrics import roc_auc_score
    sc = {**SCHED, **(sched or {})}; hp = HP; os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/result.json"):
        log(f"{arm}: result exists, skipping"); return json.load(open(f"{out}/result.json"))
    seed = sc["seed"]; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)      # pl.seed_everything(50)
    Xn, Xc, y, g = D["Xn"], D["Xc"], D["y"], D["g"]; F = len(y)
    Lit = make_modules(); net = Lit(Xn.shape[1], D["card"], hp).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=sc["t_max"], eta_min=sc["eta_min"])
    avg, swa_sched, hist, e0 = None, None, [], 0
    ck = f"{out}/ckpt.pt"
    if os.path.exists(ck):                                  # resume after a crash / preemption
        S = torch.load(ck, map_location=device, weights_only=False)
        net.load_state_dict(S["net"]); opt.load_state_dict(S["opt"]); cos.load_state_dict(S["cos"]); hist = S["hist"]; e0 = S["epoch"] + 1
        if S.get("avg") is not None:
            avg = _avg_model(net); avg.load_state_dict(S["avg"])
            swa_sched = SWALR(opt, swa_lr=sc["swa_lr"], anneal_epochs=sc["swa_anneal"], anneal_strategy="cos"); swa_sched.load_state_dict(S["swa"])
        torch.set_rng_state(S["rng"].cpu()); np.random.set_state(S["np_rng"])
        log(f"{arm}: resumed after epoch {S['epoch']}")
    yf = y.float()
    for ep in range(e0, sc["epochs"]):
        t0 = time.time()
        if ep == sc["swa_start"] and swa_sched is None:
            swa_sched = SWALR(opt, swa_lr=sc["swa_lr"], anneal_epochs=sc["swa_anneal"], anneal_strategy="cos")
        net.train(); perm = torch.randperm(F, generator=torch.Generator().manual_seed(seed * 1000 + ep)).to(device)
        acc = dict(loss=0.0, main=0.0, grp=0.0, aux=0.0); nb = 0; lr = opt.param_groups[0]["lr"]
        for lo in range(0, F, sc["batch"]):
            b = perm[lo:lo + sc["batch"]]
            y_hat, emb = net(Xc[b].long(), Xn[b])
            if arm.startswith("A"):
                main = calc_loss(y[b], y_hat, hp["margin"])
                main = main if main is not None else y_hat.sum() * 0.0
                grp = group_std(y[b], y_hat, g[b], hp["margin"])
                aux_pred = net.aux_cls(emb).squeeze(1)
                aux = nn.functional.mse_loss(aux_pred, yf[b], reduction="none").mean()     # aux mask = all rows
                loss = main + 0.1 * grp + aux * hp["aux_weight"]
            else:
                main = nn.functional.binary_cross_entropy_with_logits(y_hat, yf[b]); grp = aux = torch.zeros(())
                loss = main
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            acc["loss"] += float(loss); acc["main"] += float(main); acc["grp"] += float(grp); acc["aux"] += float(aux); nb += 1
            if not math.isfinite(float(loss)):
                raise FloatingPointError(f"{arm}: non-finite loss at epoch {ep} batch {nb}")
        if swa_sched is not None:
            avg = avg or _avg_model(net); avg.update_parameters(net); swa_sched.step()
        else:
            cos.step()
        pv = predict(net, D["Xnv"], D["Xcv"]); auc = roc_auc_score(D["yv"], pv)
        np.save(f"{out}/va_raw_ep{ep}.npy", pv.astype(np.float32))
        hist.append(dict(epoch=ep, lr=lr, auc=auc, sec=time.time() - t0, **{k: v / nb for k, v in acc.items()}))
        log(f"{arm} ep {ep:2d} lr {lr:.5f} loss {acc['loss'] / nb:.5f} (main {acc['main'] / nb:.5f} grp {acc['grp'] / nb:.5f} "
            f"aux {acc['aux'] / nb:.5f}) V2 AUC {auc:.5f} {time.time() - t0:.0f}s")
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), cos=cos.state_dict(), hist=hist, epoch=ep,
                        avg=avg.state_dict() if avg is not None else None, swa=swa_sched.state_dict() if swa_sched is not None else None,
                        rng=torch.get_rng_state(), np_rng=np.random.get_state()), ck)
        commit()
    # Lightning SWA end of training: averaged weights -> model, then BatchNorm statistics recomputed on the train data
    final = avg.module if avg is not None else net
    if avg is not None:
        bns = [m for m in final.modules() if isinstance(m, nn.BatchNorm1d)]
        for m in bns: m.reset_running_stats(); m.momentum = None
        final.train()
        with torch.no_grad():
            perm = torch.randperm(F, generator=torch.Generator().manual_seed(seed)).to(device)
            for lo in range(0, F, sc["batch"]):
                b = perm[lo:lo + sc["batch"]]; final(Xc[b].long(), Xn[b])
    pv = predict(final, D["Xnv"], D["Xcv"]); auc = roc_auc_score(D["yv"], pv)
    np.save(f"{out}/va_raw.npy", pv.astype(np.float32))
    np.save(f"{out}/va_pred.npy", (1 / (1 + np.exp(-pv.astype(np.float64)))).astype(np.float32))   # rank-preserving
    torch.save(final.state_dict(), f"{out}/model.pt")
    res = dict(status="ok", arm=arm, v2_auc_swa=auc, best_epoch_auc=max(h["auc"] for h in hist),
               best_epoch=max(hist, key=lambda h: h["auc"])["epoch"], hist=hist, hp=hp, sched=sc,
               n_fit=F, n_valid=len(D["yv"]), d_num=int(Xn.shape[1]), n_cat=int(Xc.shape[1]), card=D["card"],
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    json.dump(res, open(f"{out}/result.json", "w"), indent=1)
    if os.path.exists(ck): os.remove(ck)
    commit(); log(f"{arm}: final SWA V2 AUC {auc:.5f} (best single epoch {res['best_epoch_auc']:.5f} @ {res['best_epoch']})")
    return res


def load(root, spec_path, device, fit_n=0, va_n=0, seed=0, bands=6):
    import torch
    t0 = time.time(); meta = json.load(open(f"{root}/v2/meta.json")); N, F = meta["N"], meta["F"]
    rng = np.random.default_rng(seed)
    fit = np.arange(F) if not fit_n else np.sort(rng.choice(F, fit_n, replace=False))
    va = np.arange(F, N) if not va_n else np.sort(rng.choice(np.arange(F, N), va_n, replace=False))
    y = np.load(f"{root}/v2/y.npy")
    Xn, Xc, card = transform(root, spec_path, fit); Xnv, Xcv, _ = transform(root, spec_path, va)
    T = lambda a: torch.from_numpy(a).to(device)
    D = dict(Xn=T(Xn), Xc=T(Xc), y=T(y[fit].astype(np.int64)), g=T((fit * bands // F).astype(np.int64)),
             Xnv=T(Xnv), Xcv=T(Xcv), yv=y[va].astype(np.int64), card=card)
    print(f"loaded fit {Xn.shape} cats {Xc.shape[1]} valid {Xnv.shape} in {time.time() - t0:.0f}s", flush=True)
    return D


def run_arms(arms, root, spec_path, device, fit_n=0, va_n=0, sched=None, out_root=None, commit=lambda: None):
    out_root = out_root or f"{root}/hct"
    todo = [a for a in arms if not os.path.exists(f"{out_root}/{a}/result.json")]
    if not todo:
        return [json.load(open(f"{out_root}/{a}/result.json")) for a in arms]
    D = load(root, spec_path, device, fit_n, va_n)
    res = []
    for a in arms:
        try:
            res.append(train_arm(a, D, f"{out_root}/{a}", device, sched, commit))
        except Exception as e:
            import traceback; err = traceback.format_exc(); print(err, flush=True)
            res.append(dict(status="error", arm=a, error=err))
    return res
