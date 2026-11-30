# exp33 (v2): frozen out-of-time backtest.
#   fold A: fit days < 27 ONCE, score days 27 AND 28 with the same frozen models/encodings (1-day and 2-day horizon + pooled AUC)
#   fold B: fit days < 28, score day 28
# Every model's validation logits are written to /kaggle/working/oot/<fold>_<name>.npy as soon as it finishes.
import xgboost as xgb, torch, torch.nn as nn, math
from catboost import CatBoostClassifier, Pool
from sklearn.tree import DecisionTreeClassifier
t1 = time.time(); dev = 'cuda'; NBIN = 16; OD = '/kaggle/working/oot/'; os.makedirs(OD, exist_ok=True)
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
PQ = dict(objective='binary:logistic', eval_metric='auc', device='cuda', tree_method='hist', max_depth=8,
          learning_rate=0.08, subsample=0.8, colsample_bytree=0.4, min_child_weight=50, reg_lambda=5, max_bin=256)
TU = dict(colsample_bynode=.6, colsample_bytree=.6, subsample=.95)
maps = cat_maps(mtr); NN_, NE_ = NUM_tr.shape[1], E_tr.shape[1]; NB = NN_ + NE_
EMA_ = raw_emb_all(TR); DAYA = mtr['_day'].to_numpy().astype('datetime64[D]'); DN = [np.datetime64(d, 'D') for d in DAYS]
FOLDS = {'A': (DN[2], [DN[2], DN[3]]), 'B': (DN[3], [DN[3]])}
def fold_rows(fk):
    cut, vd = FOLDS[fk]; fi = np.where(DAYA < cut)[0]; vi = np.where(np.isin(DAYA, vd))[0]; return fi, vi
def rep(fk, l, yv, vday):
    """AUC report for a fold: per scored day and pooled."""
    out = {str(d)[-2:]: roc_auc_score(yv[vday == d], l[vday == d]) for d in FOLDS[fk][1]}
    if len(FOLDS[fk][1]) > 1: out['pool'] = roc_auc_score(yv, l)
    return out
fmt = lambda r: ' '.join(f'{k}:{v:.5f}' for k, v in r.items())
def save_col(fk, nm, l): np.save(f'{OD}{fk}_{nm}.npy', l.astype(np.float32))

class NetP(nn.Module):
    def __init__(s, F, edg, d=8, hid=(1024, 512, 256), drop=0.3, tdim=128, k=1):
        super().__init__(); s.LO, s.W_, s.BL = edg; s.k = k
        s.W = nn.Parameter(torch.randn(F, NBIN, d) * (1.0 / math.sqrt(NBIN))); s.b = nn.Parameter(torch.zeros(F, d))
        s.ua = nn.Sequential(nn.Linear(224, tdim), nn.SiLU(), nn.Linear(tdim, tdim)); s.pb = nn.Sequential(nn.Linear(224, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        d0 = F * d + F + 3 * tdim; s.bn0 = nn.BatchNorm1d(d0); layers, dd = [], d0
        for h in hid: layers += [nn.Linear(dd, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(drop)]; dd = h
        s.mlp = nn.Sequential(*layers)
        if k > 1: s.R = nn.Parameter(torch.where(torch.rand(k, d0) < .5, -1.0, 1.0)); s.hw = nn.Parameter(torch.randn(k, dd) * (1 / math.sqrt(dd))); s.hb = nn.Parameter(torch.zeros(k))
        else: s.out = nn.Linear(dd, 1)
    def forward(s, x, xe):
        nanm = torch.isnan(x); x = torch.where(nanm, s.BL.expand_as(x), x)
        z = ((x[:, :, None] - s.LO) / s.W_).clamp(0, 1); e = torch.relu(torch.einsum('bfk,fkd->bfd', z, s.W) + s.b).flatten(1)
        u = s.ua(xe[:, :224]); p = s.pb(xe[:, 224:]); h = s.bn0(torch.cat([e, nanm.float(), u, p, u * p], 1))
        if s.k == 1: return s.out(s.mlp(h)).squeeze(1)
        B = h.shape[0]; hk = (h[:, None, :] * s.R[None]).reshape(B * s.k, -1); o = s.mlp(hk).reshape(B, s.k, -1)
        return (o * s.hw[None]).sum(-1) + s.hb
def mask_batch(x, xe, g, p_num=0.10, p_emb=0.25):   # plain feature dropout (NOT the two-view contrastive objective)
    x = torch.where(torch.rand(x.shape, device=dev, generator=g) < p_num, torch.full_like(x, float('nan')), x)
    m = (torch.rand(xe.shape[0], 14, device=dev, generator=g) < p_emb / 7).repeat_interleave(32, 1)
    return x, xe.masked_fill(m, 0.0)
@torch.no_grad()
def predict(m, bs=8192):
    m.eval(); out = []
    for i in range(0, len(XV), bs):
        o = m(XV[i:i + bs], EMV[i:i + bs]); out.append((o if o.dim() == 1 else o.mean(1)).float())
    return torch.sigmoid(torch.cat(out)).cpu().numpy()
def train_p(edg='q', k=1, mask=False, seed=0, epochs=3, lr=2e-3, bs=4096, drop=0.3, wd=1e-5, hid=(1024, 512, 256), d=8):
    torch.manual_seed(seed); m = NetP(NB, EDG[edg], d=d, k=k, drop=drop, hid=hid).to(dev); n = len(YF)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd); sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * math.ceil(n / bs), pct_start=0.1)
    lf = nn.BCEWithLogitsLoss(); g = torch.Generator(device=dev).manual_seed(seed)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(n, device=dev, generator=g)
        for i in range(0, n, bs):
            b = perm[i:i + bs]; xb, eb = XF[b], EMF[b]
            if mask: xb, eb = mask_batch(xb, eb, g)
            o = m(xb, eb); loss = lf(o, YF[b]) if o.dim() == 1 else lf(o, YF[b][:, None].expand_as(o))
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    p = predict(m); del m, opt; torch.cuda.empty_cache(); return p
def edges_t(E):
    E = E.astype(np.float32); return (torch.from_numpy(E[:, :-1]).to(dev), torch.from_numpy(np.maximum(E[:, 1:] - E[:, :-1], 1e-6)).to(dev), torch.from_numpy(E[:, 0] - 1.0).to(dev))
def ple(X, edges):
    out = []
    for (j, e) in edges:
        x = X[:, j]; z = np.clip((x[:, None] - e[None, :-1]) / np.maximum(e[None, 1:] - e[None, :-1], 1e-12), 0, 1); z[~np.isfinite(x)] = 0; out.append(z.astype(np.float32))
    return np.hstack(out)
NNM = NUMC + ENAMES
PLEC = [c for c in dict.fromkeys(['xcos63', 'xcos46', 'feature352', 'feature410', 'feature54', 'feature493', 'feature419', 'feature514', 'feature418', 'feature441', 'feature454', 'feature463', 'xdot63', 'xdot46', 'na6', 'nb3', 'na4', 'nb6']) if c in NNM]
def build_fold(fk):
    fi, vi = fold_rows(fk); cut, vd = FOLDS[fk]
    mf = mtr.filter(pl.Series(DAYA < cut)); mv = mtr.filter(pl.Series(np.isin(DAYA, vd))); yf = mf['watched'].to_numpy(); yv = mv['watched'].to_numpy()
    Ef, en = enc(mf, mf, maps, True, cross=False); Ev, _ = enc(mv, mf, maps, False, cross=False)
    Xf = np.empty((len(fi), NB + Ef.shape[1]), np.float32); Xf[:, :NN_] = NUM_tr[fi]; Xf[:, NN_:NB] = E_tr[fi]; Xf[:, NB:] = Ef
    Xv = np.empty((len(vi), NB + Ev.shape[1]), np.float32); Xv[:, :NN_] = NUM_tr[vi]; Xv[:, NN_:NB] = E_tr[vi]; Xv[:, NB:] = Ev
    return fi, vi, mf, mv, yf, yv, Xf, Xv, NUMC + ENAMES + en

