# exp54: EXACT s12 MIRROR backtest + combined candidate blend with leave-one-out ablations.
#  Fixes the validation shortcomings found on 23 Nov:
#   (1) the old backtest proxy (4 XGB at lr .08, early-stopped) was not s12 -> here every family copies s12's members
#       (14 XGB from subcfg12 incl. the feature-selected member, 7 CatBoost, 5 NetS-LD, 5 NetS-PLE, 4 NetP q/AUC), same blend;
#   (2) early stopping on the scored day flattered trees -> here fixed rounds, NO early stopping; each tree model is trained to 1.25x the
#       s12 rounds and scored at 0.50 / 0.75 / 1.00 / 1.25 x (round-scaling check). Primary mirror = data-proportional fraction
#       (fold A fits 2 of s12's 4 days -> 0.50 x; fold B fits 3 -> 0.75 x). v2 (after the V3 host-memory crash): trees trained to 1.0x and scored
#       at .5/.75/1x; candidate columns appended once, base models use column subsets (XGB chunk iterator, CatBoost ignored_features) -> no copies;
#       every member saved to oot/ as soon as it finishes. v3 (after the v2 crash in the nets): low-memory nets (scored rows prepared and
#       predicted in chunks) + RESUME (v5: CatBoost Pool freed after each CatBoost stage - v4 died in fold-B candidate XGBoost with the base Pool
#       still alive; [mem] lines log process and available memory per stage): member files of an earlier run attached as input (/kaggle/input/**/e54_<fold>_<name>.npy) are loaded, not retrained;
#   (3) test has 16% unseen posts (B28 9%, A28 20%) -> also report AUC reweighted to a 16% cold share (A28c, B28c).
#  Candidates (all trained in the same run, judged inside the mirror blend):
#   T   time of day (two continuous clocks from the row's own timestamp: UTC hour, hours since the 18:00 UTC partition boundary) in ALL families
#   N   new-post features (aimed at ranking unseen posts): content-cluster target encodings ('posts that look like this one': KMeans 64/512 on the
#       post's own content vectors, clusters fitted on fit-day posts) and the creator's DEBUT watch rate (how this creator's posts did on their first
#       day), both leave-one-day-out on fit rows, all fit days for scored rows. T and N go into the same candidate feature block; single-XGB arms
#       (base / +T / +N / +T+N) attribute the gain between them.
#   X01 extra XGB member at lr .01;  C02 two CatBoost members at lr .02;  SL6 two NetS members at lr 6e-3;  PB2 two NetP members at batch 2048
#   W   weights .30/.30/.25/.15;  P probability-space averaging (alternative to logit averaging)
#  Every row's prediction uses only its own features + training-day statistics (row-independent; no test rows used anywhere).
#  All validation logits are saved to /kaggle/working/oot/ (npz per fold) so later blend analyses can run on CPU from this output.
# ---- low-memory prelude (24 Nov): log memory; keep the 2.75 GB raw-vector array on disk (memory-mapped) instead of in RAM ----
def memlog(stage):
    try:
        import psutil; vm = psutil.virtual_memory(); rss = psutil.Process().memory_info().rss / 2**30
        print(f'   [mem] {stage}: process {rss:.1f} GiB | available {vm.available / 2**30:.1f} of {vm.total / 2**30:.1f} GiB', flush=True)
    except Exception: pass
memlog('start')
if not isinstance(EMA_, np.memmap):
    np.save(CACHE + 'ema_raw.npy', EMA_); del EMA_; gc.collect(); EMA_ = np.load(CACHE + 'ema_raw.npy', mmap_mode='r')
memlog('raw vectors memory-mapped')
t0_ = time.time(); RSC = 1.0; R54 = {}
_P = dict(objective='binary:logistic', eval_metric='auc', device='cuda', tree_method='hist', max_depth=8,
          learning_rate=0.05, subsample=0.8, colsample_bytree=0.4, min_child_weight=50, reg_lambda=5, max_bin=256)
_C0 = dict(_P, max_depth=7, learning_rate=0.03, min_child_weight=50, colsample_bytree=0.4)
_C1 = dict(_P, max_depth=10, learning_rate=0.03, min_child_weight=100, colsample_bytree=0.3)
_C2 = dict(_P, max_depth=8, learning_rate=0.015, min_child_weight=50, colsample_bytree=0.3)
SUBX = [(dict(_C0, seed=0), 790), (dict(_C0, seed=10), 790), (dict(_C1, seed=1), 675), (dict(_C1, seed=11), 675),
        (dict(_C2, seed=3), 1600), (dict(_C2, seed=13), 1600), (dict(_C0, seed=5, _sel=0.35), 790),
        (dict(_C0, seed=20, colsample_bytree=0.6, colsample_bynode=0.6, subsample=0.95), 790),
        (dict(_C1, seed=21, colsample_bytree=0.55, colsample_bynode=0.55, subsample=0.95), 675),
        (dict(_C2, seed=23, colsample_bytree=0.55, colsample_bynode=0.55, subsample=0.95), 1600),
        (dict(_C0, seed=30), 790), (dict(_C1, seed=31), 675),
        (dict(_C0, seed=40, colsample_bytree=0.6, colsample_bynode=0.6, subsample=0.95), 790),
        (dict(_C1, seed=41, colsample_bytree=0.55, colsample_bynode=0.55, subsample=0.95), 675)]
X01 = (dict(_C0, seed=50, learning_rate=0.01), 2370)
_K0 = [(dict(grow_policy='Lossguide', max_leaves=1023, min_data_in_leaf=400, learning_rate=0.03, l2_leaf_reg=15, border_count=254), 850),
       (dict(grow_policy='Lossguide', max_leaves=511, min_data_in_leaf=300, learning_rate=0.04, l2_leaf_reg=10), 655),
       (dict(grow_policy='Lossguide', max_leaves=255, min_data_in_leaf=200, learning_rate=0.05, l2_leaf_reg=10), 630)]
# s12 CatBoost family = all 10 'cat' members of subcfg12: 3 configs x 2 seeds + c6 x 2 + c1 x 2
SUBC = _K0 + [(dict(kw, random_seed=7), it) for kw, it in _K0] \
     + [(dict(grow_policy='Lossguide', max_leaves=511, min_data_in_leaf=100, learning_rate=0.04, l2_leaf_reg=30, random_strength=2, random_seed=10 + s), 850) for s in (0, 1)] \
     + [(dict(grow_policy='Lossguide', max_leaves=1023, min_data_in_leaf=300, learning_rate=0.04, l2_leaf_reg=3, random_strength=2, random_seed=20 + s), 850) for s in (0, 1)]
C02 = [(dict(grow_policy='Lossguide', max_leaves=1023, min_data_in_leaf=400, learning_rate=0.02, l2_leaf_reg=15, border_count=254, random_seed=30), 1275),
       (dict(grow_policy='Lossguide', max_leaves=511, min_data_in_leaf=100, learning_rate=0.02, l2_leaf_reg=30, random_strength=2, random_seed=31), 1700)]
NETP_CFG = [(0, 0.0), (1, 0.0), (2, 0.5), (3, 0.5)]
FR = (0.5, 0.75, 1.0); FSC = {'A': 0.5, 'B': 0.75}; ftag = lambda f: f'f{int(round(f * 100))}'
print('exp54 config: XGB', len(SUBX), 'Cat', len(SUBC), 'NetP', len(NETP_CFG), 'NetS 5 + PLE 5; candidates T+N X01 C02 SL6 PB2 W P', flush=True)

TSMS = mtr[T].dt.replace_time_zone(None).dt.timestamp('ms').to_numpy().astype(np.float64) if mtr[T].dtype.time_zone else mtr[T].dt.timestamp('ms').to_numpy().astype(np.float64)
TODH = ((TSMS % 86400000.0) / 3.6e6).astype(np.float32); TOD2 = np.stack([TODH, (TODH + 6.0) % 24.0], 1).astype(np.float32)   # UTC hour, hours since 18:00 UTC
PCODE = mtr['feature24'].fill_null('__na__').cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
CCODE = mtr['feature23'].fill_null('__na__').cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
YALL = mtr['watched'].to_numpy().astype(np.float64)
def post_vec(rows):
    V = EMA_[rows, 224:448].reshape(len(rows), 7, 32).astype(np.float32); n = np.linalg.norm(V, axis=2, keepdims=True)
    V = np.where(n > 1e-8, V / np.maximum(n, 1e-8), 0.0).reshape(len(rows), 224); return V, (n[:, :, 0] > 1e-8).any(1)
def lodo_te(kf, df_, yf_, mf_, kv, M_=30.0):
    """target encoding of integer keys: fit rows use stats from the OTHER fit days (leave-one-day-out), scored rows use all fit days.
    mf_ selects which fit rows contribute statistics; keys < 0 = missing -> prior with zero count."""
    prior = float(yf_[mf_].mean()); K = int(max(kf.max(), kv.max())) + 2; nd = int(df_.max()) + 1
    kk = np.where(kf < 0, K - 1, kf); kvv = np.where(kv < 0, K - 1, kv); idx = (kk * nd + df_)[mf_]
    cnt = np.bincount(idx, minlength=K * nd).reshape(K, nd).astype(np.float64); sm = np.bincount(idx, weights=yf_[mf_], minlength=K * nd).reshape(K, nd)
    cnt[K - 1] = 0; sm[K - 1] = 0; ct, st_ = cnt.sum(1), sm.sum(1)
    nf = ct[kk] - cnt[kk, df_]; sf = st_[kk] - sm[kk, df_]; nv = ct[kvv]; sv = st_[kvv]
    return np.stack([(sf + prior * M_) / (nf + M_), np.log1p(nf)], 1).astype(np.float32), np.stack([(sv + prior * M_) / (nv + M_), np.log1p(nv)], 1).astype(np.float32)
def new_post_feats(fi, vi):
    from sklearn.cluster import MiniBatchKMeans
    df_ = np.unique(DAYA[fi], return_inverse=True)[1]; yf_ = YALL[fi]; allm = np.ones(len(fi), bool)
    _, first = np.unique(PCODE[fi], return_index=True); Vp, okp = post_vec(fi[first]); Vp = Vp[okp]   # one vector per fit post
    outs_f, outs_v, names = [], [], []
    for k in (64, 512):
        km = MiniBatchKMeans(n_clusters=min(k, max(2, len(Vp) // 20)), random_state=0, batch_size=4096, n_init=3).fit(Vp)
        def lab(rows):
            out = np.empty(len(rows), np.int64)
            for i in range(0, len(rows), 200000):
                V, ok = post_vec(rows[i:i + 200000]); out[i:i + 200000] = np.where(ok, km.predict(V), -1)
            return out
        a, b = lodo_te(lab(fi), df_, yf_, allm, lab(vi)); outs_f.append(a); outs_v.append(b); names += [f'pclu{k}_te', f'pclu{k}_n']
    pf_ = PCODE[fi]; fd_ = df_.copy(); firstday = np.full(int(pf_.max()) + 1, 10 ** 6); np.minimum.at(firstday, pf_, fd_); deb = fd_ == firstday[pf_]
    a, b = lodo_te(CCODE[fi], df_, yf_, deb, CCODE[vi]); outs_f.append(a); outs_v.append(b); names += ['cre_debut_te', 'cre_debut_n']
    return np.hstack(outs_f), np.hstack(outs_v), names

class NetP54(nn.Module):
    def __init__(s, F, edg, d=8, hid=(1024, 512, 256), drop=0.3, tdim=128):
        super().__init__(); s.LO, s.W_, s.BL = edg
        s.W = nn.Parameter(torch.randn(F, NBIN, d) * (1.0 / math.sqrt(NBIN))); s.b = nn.Parameter(torch.zeros(F, d))
        s.ua = nn.Sequential(nn.Linear(224, tdim), nn.SiLU(), nn.Linear(tdim, tdim)); s.pb = nn.Sequential(nn.Linear(224, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        d0 = F * d + F + 3 * tdim; s.bn0 = nn.BatchNorm1d(d0); layers, dd = [], d0
        for h in hid: layers += [nn.Linear(dd, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(drop)]; dd = h
        s.mlp = nn.Sequential(*layers); s.out = nn.Linear(dd, 1)
    def forward(s, x, xe):
        nanm = torch.isnan(x); x = torch.where(nanm, s.BL.expand_as(x), x)
        z = ((x[:, :, None] - s.LO) / s.W_).clamp(0, 1); e = torch.relu(torch.einsum('bfk,fkd->bfd', z, s.W) + s.b).flatten(1)
        u = s.ua(xe[:, :224]); p = s.pb(xe[:, 224:]); return s.out(s.mlp(s.bn0(torch.cat([e, nanm.float(), u, p, u * p], 1)))).squeeze(1)
def netp_fit(XFt, EFt, YFt, XVt, EVt, edg, seed, aucw=0.0, epochs=3, lr=4e-3, bs=4096):
    torch.manual_seed(seed); m = NetP54(XFt.shape[1], edg).to(dev); n = len(YFt)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-5); sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * math.ceil(n / bs), pct_start=0.1)
    lf = nn.BCEWithLogitsLoss(); g = torch.Generator(device=dev).manual_seed(seed)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(n, device=dev, generator=g)
        for i in range(0, n, bs):
            b = perm[i:i + bs]; yb = YFt[b]; o = m(XFt[b], EFt[b]); loss = lf(o, yb)
            if aucw > 0:
                pi = torch.nonzero(yb > .5).squeeze(1); ni = torch.nonzero(yb < .5).squeeze(1)
                if len(pi) > 0:
                    a = pi[torch.randint(len(pi), (8192,), device=dev, generator=g)]; c = ni[torch.randint(len(ni), (8192,), device=dev, generator=g)]
                    loss = loss + aucw * nn.functional.softplus(-(o[a] - o[c])).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    m.eval()
    if XVt is None: del opt; return m
    out = []
    with torch.no_grad():
        for i in range(0, len(XVt), 16384): out.append(m(XVt[i:i + 16384], EVt[i:i + 16384]).float())
    o = torch.cat(out).cpu().numpy(); del m, opt; torch.cuda.empty_cache(); return o.astype(np.float32)
def aug(X, extra):
    Z = np.empty((X.shape[0], X.shape[1] + extra.shape[1]), np.float32); Z[:, :X.shape[1]] = X; Z[:, X.shape[1]:] = extra; return Z

class CIt(xgb.DataIter):
    """feeds row chunks (optionally a column subset) of a big matrix to QuantileDMatrix, so no full-size copy is ever made."""
    def __init__(s, X, y, cols, names, bs=131072): s.X, s.y, s.cols, s.names, s.bs, s.i = X, y, cols, names, bs, 0; super().__init__()
    def next(s, input_data):
        if s.i >= len(s.X): return 0
        j = min(s.i + s.bs, len(s.X)); c = s.X[s.i:j]; c = c[:, s.cols] if s.cols is not None else c
        if s.y is None: input_data(data=c, feature_names=s.names)
        else: input_data(data=c, label=s.y[s.i:j], feature_names=s.names)
        s.i = j; return 1
    def reset(s): s.i = 0
# ---- resume: members already computed by an earlier (crashed) run, attached as input, are loaded instead of retrained ----
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
print('inputs attached:', sorted({p_.split('/')[3] for p_ in glob.glob('/kaggle/input/*/*')}) if os.path.isdir('/kaggle/input') else [], flush=True)
CACHE54 = {os.path.basename(f_)[:-4]: f_ for f_ in glob.glob('/kaggle/input/**/e54_*_*.npy', recursive=True)}
print('exp54 resume cache:', len(CACHE54), 'member files found in /kaggle/input', flush=True)
def memlog(stage):
    try:
        import psutil; vm = psutil.virtual_memory(); rss = psutil.Process().memory_info().rss / 2**30
        print(f'   [mem] {stage}: process {rss:.1f} GiB | available {vm.available / 2**30:.1f} of {vm.total / 2**30:.1f} GiB', flush=True)
    except Exception: pass
def cget(fk, nm):
    f_ = CACHE54.get(f'e54_{fk}_{nm}'); return None if f_ is None else np.load(f_)
def build_fold_ext(fk, EXTf, EXTv):
    """defs33.build_fold with the candidate columns appended in place (one allocation per matrix)."""
    fi, vi = fold_rows(fk); cut, vd = FOLDS[fk]
    mf = mtr.filter(pl.Series(DAYA < cut)); mv = mtr.filter(pl.Series(np.isin(DAYA, vd))); yf = mf['watched'].to_numpy(); yv = mv['watched'].to_numpy()
    Ef, en = enc(mf, mf, maps, True, cross=False); Ev, _ = enc(mv, mf, maps, False, cross=False); F0 = NB + Ef.shape[1]; ne = EXTf.shape[1]
    Xf = np.empty((len(fi), F0 + ne), np.float32); Xf[:, :NN_] = NUM_tr[fi]; Xf[:, NN_:NB] = E_tr[fi]; Xf[:, NB:F0] = Ef; del Ef; Xf[:, F0:] = EXTf
    Xv = np.empty((len(vi), F0 + ne), np.float32); Xv[:, :NN_] = NUM_tr[vi]; Xv[:, NN_:NB] = E_tr[vi]; Xv[:, NB:F0] = Ev; del Ev; Xv[:, F0:] = EXTv
    return mf, mv, yf, yv, Xf, Xv, NUMC + ENAMES + en, F0

def run_nets(NUMB_F, NUMB_V, EXTf, EXTv, EXTn, yf, fi, vi, rec, use_cache=True):
    """v4: nets for both variants. Scored rows are prepared and predicted in 131k-row chunks; NetP is evaluated in 16k-row sub-batches
    (v3 died: a whole 131k chunk through NetP's bin expansion needed 3.3 GB of GPU memory)."""
    EMF_np = EMA_[fi]; CH = 131072; SB = 16384; torch.cuda.empty_cache(); gc.collect()
    for tag in ('c', 'b'):
        names = [f'{tag}np{k}' for k in range(len(NETP_CFG))] + (['cpb2_0', 'cpb2_1'] if tag == 'c' else []) + [f'{tag}ns{s}' for s in range(5)] \
              + (['csl6_0', 'csl6_1'] if tag == 'c' else []) + [f'{tag}nn{s}' for s in range(5)]
        need = [n_ for n_ in names if not (use_cache and from_cache([n_], [True]))]
        if not need: continue
        XF2 = aug(NUMB_F, EXTf) if tag == 'c' else NUMB_F; F2 = XF2.shape[1]; nnm_ = NNM + (EXTn if tag == 'c' else [])
        rawv = (lambda i, j: aug(NUMB_V[i:j], EXTv[i:j])) if tag == 'c' else (lambda i, j: np.array(NUMB_V[i:j]))
        NP_ = [(f'{tag}np{k}', sd, aw, 4096) for k, (sd, aw) in enumerate(NETP_CFG)] + ([(f'cpb2_{s}', 60 + s, 0.0, 2048) for s in (0, 1)] if tag == 'c' else [])
        NP_ = [t_ for t_ in NP_ if t_[0] in need]; MP = []
        if NP_:
            smp = np.random.default_rng(0).choice(len(XF2), min(300000, len(XF2)), replace=False)
            Eq = np.nanquantile(XF2[smp].astype(np.float64), np.linspace(0, 1, NBIN + 1), axis=0).T; edg = edges_t(np.where(np.isfinite(Eq), Eq, 0))
            XFt = torch.from_numpy(XF2).to(dev); EFt = torch.from_numpy(EMF_np).to(dev); YFt = torch.from_numpy(yf.astype(np.float32)).to(dev)
            for nm, sd, aw, bs_ in NP_: MP.append((nm, netp_fit(XFt, EFt, YFt, None, None, edg, sd, aucw=aw, bs=bs_)))
            del XFt, EFt, YFt; torch.cuda.empty_cache(); gc.collect()
        s_ = np.random.default_rng(5).choice(len(XF2), min(100000, len(XF2)), replace=False); edges = []
        for c in PLEC:
            j = nnm_.index(c); x = XF2[s_, j]; x = x[np.isfinite(x)]; e = np.unique(np.quantile(x, np.linspace(0, 1, 17)))
            if len(e) > 2: edges.append((j, e))
        PFf = ple(XF2, edges); st = tfm_inplace(XF2)
        tn_ = lambda A_, seed, lr=4e-3, drop=.45: train_nn(A_, EMF_np, yf, dict(hid=(1024, 512, 256), drop=drop), 5, lr, seed)
        MS = [(f'{tag}ns{s}', s, 4e-3) for s in range(5)] + ([(f'csl6_{s}', 70 + s, 6e-3) for s in (0, 1)] if tag == 'c' else [])
        MS = [(nm, tn_(XF2, sd, lr=lr_)) for nm, sd, lr_ in MS if nm in need]
        MN = [(f'{tag}nn{s}', 100 + s) for s in range(5) if f'{tag}nn{s}' in need]
        if MN:
            XFP = np.empty((len(XF2), F2 + PFf.shape[1]), np.float32); XFP[:, :F2] = XF2; XFP[:, F2:] = PFf; del XF2, PFf; gc.collect()
            MN = [(nm, tn_(XFP, sd)) for nm, sd in MN]; del XFP
        else: del XF2, PFf
        gc.collect()
        out = {nm: [] for nm, _ in MP + MS + MN}
        with torch.no_grad():
            for i in range(0, len(vi), CH):
                j = min(i + CH, len(vi)); xr = rawv(i, j); ev = EMA_[vi[i:j]]
                if MP:
                    xt = torch.from_numpy(xr).to(dev); et = torch.from_numpy(ev).to(dev)
                    for nm, m in MP: out[nm].append(torch.cat([m(xt[q:q + SB], et[q:q + SB]).float() for q in range(0, len(xt), SB)]).cpu().numpy())
                    del xt, et
                pv = ple(xr, edges) if MN else None; tfm_inplace(xr, st)
                for nm, m in MS: out[nm].append(lg(pred_nn(m, xr, ev)))
                if MN:
                    xp = np.hstack([xr, pv])
                    for nm, m in MN: out[nm].append(lg(pred_nn(m, xp, ev)))
        for nm, _ in MP + MS + MN: rec(nm, np.concatenate(out[nm]))
        del MP, MS, MN, out; torch.cuda.empty_cache(); gc.collect()


for fk in ('A', 'B'):
    fi, vi = fold_rows(fk); vday = DAYA[vi]; R = {}; fs = FSC[fk]
    NWf, NWv, NWn = new_post_feats(fi, vi)
    EXTf = np.hstack([TOD2[fi], NWf]); EXTv = np.hstack([TOD2[vi], NWv]); EXTn = ['tod_utc_h', 'tod_part_h'] + NWn; del NWf, NWv; gc.collect()
    mf, mv, yf, yv, Xf, Xv, FE, F0 = build_fold_ext(fk, EXTf, EXTv); FEA = FE + EXTn; BASEC = list(range(F0)); EXTC = list(range(F0, F0 + len(EXTn)))
    cnt = mf.group_by('feature24').len().drop_nulls('feature24'); sup = mv.select('feature24').join(cnt, on='feature24', how='left')['len'].fill_null(0).to_numpy(); cold_ = sup == 0
    print(f'#### fold {fk}: fit rows {len(fi)} eval rows {len(vi)} base features {F0} (+{len(EXTn)} candidate) cold share {np.mean(cold_):.4f} {time.time()-t0_:.0f}s', flush=True)
    for j, c in enumerate(EXTn):
        x = EXTv[:, j]; print(f'   {fk} {c}: scored-row AUC {roc_auc_score(yv, x):.4f} | within new posts {roc_auc_score(yv[cold_], x[cold_]):.4f}', flush=True)
    def rec(nm, l, show=True, cached=False):
        R[nm] = np.asarray(l, np.float32); np.save(f'{OD}e54_{fk}_{nm}.npy', R[nm])
        if show: print(f'  {fk} {nm} {fmt(rep(fk, R[nm], yv, vday))} {time.time()-t0_:.0f}s' + (' (from cache)' if cached else ''), flush=True)
    def from_cache(names, show):
        arrs = [cget(fk, n_) for n_ in names]
        if any(a_ is None for a_ in arrs): return False
        for n_, a_, sh in zip(names, arrs, show): rec(n_, a_, show=sh, cached=True)
        return True
    def qdm(cols):
        nm_ = [FEA[j] for j in cols]; d1 = xgb.QuantileDMatrix(CIt(Xf, yf, cols, nm_), max_bin=256); d2 = xgb.QuantileDMatrix(CIt(Xv, None, cols, nm_), ref=d1, max_bin=256); return d1, d2, nm_
    def run_trees(tag, cols, extra_x=False, extra_c=False):
        global PF
        todo = [(f'{tag}x{k}', p, r) for k, (p, r) in enumerate(SUBX)] + ([('cx01', X01[0], X01[1])] if extra_x else [])
        todo = [t_ for t_ in todo if not from_cache([f'{t_[0]}_{ftag(f)}' for f in FR], [f in (fs, 1.0) for f in FR])]
        memlog(f'{tag} XGBoost stage start ({len(todo)} to train)')
        if todo: d1, d2, nm_ = qdm(cols)
        for nm, p, r in todo:
            p = dict(p); sel = p.pop('_sel', None); rr = max(int(r * RSC), 4)
            if sel is None:
                b = xgb.train(p, d1, rr); dv = d2
            else:
                bq = xgb.train(dict(p, learning_rate=0.08, max_depth=8), d1, max(int(150 * RSC), 4)); gq = bq.get_score(importance_type='gain'); del bq
                rk = sorted(nm_, key=lambda c: -gq.get(c, 0.0)); keep = set(rk[:int(len(nm_) * sel)]); SC = [cols[j] for j, c in enumerate(nm_) if c in keep]
                s1, dv, _ = qdm(SC); b = xgb.train(p, s1, rr); del s1
            for f in FR: rec(f'{nm}_{ftag(f)}', lg(b.predict(dv, iteration_range=(0, max(int(round(f * rr)), 1)))), show=(f in (fs, 1.0)))
            del b; gc.collect()
            if sel is not None: del dv
        if todo: del d1, d2; gc.collect()
        ign = [j for j in range(Xf.shape[1]) if j not in set(cols)]
        todo = [(f'{tag}c{k}', kw, it) for k, (kw, it) in enumerate(SUBC)] + ([(f'cc02_{k}', kw, it) for k, (kw, it) in enumerate(C02)] if extra_c else [])
        todo = [t_ for t_ in todo if not from_cache([f'{t_[0]}_{ftag(f)}' for f in FR], [f in (fs, 1.0) for f in FR])]
        if todo and PF is None: memlog('before CatBoost Pool'); PF = Pool(Xf, yf); memlog('CatBoost Pool built')
        for nm, kw, it in todo:
            rr = max(int(it * RSC), 4); kw_ = {'border_count': 128, **kw}
            if ign: kw_['ignored_features'] = ign
            try:
                cb = CatBoostClassifier(task_type='GPU', devices='0', iterations=rr, verbose=0, **kw_); cb.fit(PF); XV_ = Xv
            except Exception as ex:   # fallback if ignored_features is refused: temporary column-subset copy
                print('   ignored_features failed, using a column copy:', str(ex)[:120], flush=True); kw_.pop('ignored_features', None)
                pf_ = Pool(np.ascontiguousarray(Xf[:, cols]), yf); cb = CatBoostClassifier(task_type='GPU', devices='0', iterations=rr, verbose=0, **kw_); cb.fit(pf_); del pf_; XV_ = np.ascontiguousarray(Xv[:, cols])
            for f in FR: rec(f'{nm}_{ftag(f)}', cb.predict(XV_, prediction_type='RawFormulaVal', ntree_end=max(int(round(f * rr)), 1)), show=(f in (fs, 1.0)))
            del cb, XV_; gc.collect()
        PF = None; gc.collect(); memlog(f'{tag} CatBoost done, Pool released')   # v5: the Pool (several GB) must not live into the next XGBoost stage
    # PREFLIGHT (v4): run the complete nets code path on 20k fit rows and two full-size scored chunks before any long training, so a code or
    # memory error in the last stage shows up in the first minutes instead of after the trees. Results are discarded.
    _pf, _pv = np.arange(min(20000, len(fi))), np.arange(min(262144, len(vi))); t_pf = time.time()
    run_nets(np.ascontiguousarray(Xf[_pf, :NB]), np.ascontiguousarray(Xv[_pv, :NB]), EXTf[_pf], EXTv[_pv], EXTn, yf[_pf], fi[_pf], vi[_pv], lambda *a_, **k_: None, use_cache=False)
    print(f'  {fk} PREFLIGHT nets OK ({time.time()-t_pf:.0f}s; GPU peak {torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0:.1f} GiB)', flush=True)
    PF = None
    run_trees('b', BASEC)
    # attribution: one s12 C0-config XGB on base / +T / +N / +T+N, fixed data-proportional rounds (column subsets, no copies)
    for an, cols in (('base', BASEC), ('T', BASEC + EXTC[:2]), ('N', BASEC + EXTC[2:]), ('TN', BASEC + EXTC)):
        if from_cache([f'att_{an}'], [True]): continue
        a1, a2, _ = qdm(cols); b = xgb.train(dict(_C0, seed=77), a1, max(int(790 * RSC * fs), 4)); rec(f'att_{an}', lg(b.predict(a2))); del a1, a2, b; gc.collect()
    run_trees('c', BASEC + EXTC, extra_x=True, extra_c=True)
    PF = None; gc.collect()
    # ---- nets (v4) ----
    NUMB_F = np.ascontiguousarray(Xf[:, :NB]); NUMB_V = np.ascontiguousarray(Xv[:, :NB]); del Xf, Xv; gc.collect()
    memlog('nets stage start'); run_nets(NUMB_F, NUMB_V, EXTf, EXTv, EXTn, yf, fi, vi, rec); memlog('nets done')
    del NUMB_F, NUMB_V, mf, mv; gc.collect()
    R54[fk] = dict(R=R, y=yv, day=vday, sup=sup)
    np.savez_compressed(f'{OD}e54_{fk}.npz', y=yv, day=vday.astype('int64'), sup=sup, **R); print(f'  saved {OD}e54_{fk}.npz ({len(R)} members) {time.time()-t0_:.0f}s', flush=True)
    R54[fk]['R'] = None; del R; gc.collect(); memlog(f'fold {fk} done, its predictions released (reloaded for the analysis)')

# ---------------- analysis (CPU) ----------------
for fk in R54:
    _z = np.load(f'{OD}e54_{fk}.npz'); R54[fk]['R'] = {k: _z[k] for k in _z.files if k not in ('y', 'day', 'sup')}
COLD_T = 0.16
SPL = []
for fk, D_ in R54.items():
    for dd in np.unique(D_['day']): SPL.append((fk, f'{fk}{str(dd)[-2:]}', D_['day'] == dd))
def EV(fn):
    out = {}
    for fk, nm, m in SPL:
        D_ = R54[fk]; z = fn(D_['R'], fk); y = D_['y']; out[nm] = roc_auc_score(y[m], z[m])
        if fk == 'A' and nm.endswith('28'): out['Apool'] = roc_auc_score(y, z)
        if nm.endswith('28'):
            cold = D_['sup'][m] == 0; w = np.where(cold, COLD_T / max(cold.mean(), 1e-9), (1 - COLD_T) / max(1 - cold.mean(), 1e-9))
            out[nm + 'c'] = roc_auc_score(y[m], z[m], sample_weight=w)
    return out
fm = lambda r, ref=None: ' '.join(f'{k}={v:.5f}' + (f'({v - ref[k]:+.5f})' if ref else '') for k, v in r.items())
sig = lambda z: 1.0 / (1.0 + np.exp(-z))
W0 = (.35, .25, .25, .15); W1 = (.30, .30, .25, .15)
def fams(R, fk, t='b', x01=False, c02=False, sl6=False, pb2=False, frac=None):
    f = ftag(FSC[fk] if frac is None else frac)
    X = [f'{t}x{k}_{f}' for k in range(len(SUBX))] + ([f'cx01_{f}'] if x01 else [])
    C = [f'{t}c{k}_{f}' for k in range(len(SUBC))] + ([f'cc02_{k}_{f}' for k in range(len(C02))] if c02 else [])
    NS = [f'{t}ns{s}' for s in range(5)] + (['csl6_0', 'csl6_1'] if sl6 else []); NNp = [f'{t}nn{s}' for s in range(5)]
    Q = [f'{t}np{k}' for k in range(len(NETP_CFG))] + (['cpb2_0', 'cpb2_1'] if pb2 else [])
    return X, C, NS, NNp, Q
def BL(t='b', x01=False, c02=False, sl6=False, pb2=False, w=W0, prob=False, frac=None):
    def fn(R, fk):
        X, C, NS, NNp, Q = fams(R, fk, t, x01, c02, sl6, pb2, frac)
        tr = sig if prob else (lambda z: z); a = lambda ks: np.mean([tr(R[k]) for k in ks], 0)
        return w[0] * a(X) + w[1] * a(C) + w[2] * (a(NS) + a(NNp)) / 2 + w[3] * a(Q)
    return fn
print('#### 1. S12 MIRROR (base features, s12 members & weights, fixed rounds at data-proportional fraction A .50 / B .75, logit averaging)', flush=True)
M0 = EV(BL()); print(' mirror s12          ', fm(M0), flush=True)
print('#### 2. ROUND SCALING (all tree members at the same fraction of s12 rounds; nets unchanged)', flush=True)
for f in FR:
    print(f'  blend @ {f:.2f}x       ', fm(EV(BL(frac=f)), M0), flush=True)
    for fam_i, nm_ in ((0, 'XGB'), (1, 'Cat')):
        print(f'    {nm_} family @ {f:.2f}x', fm(EV(lambda R, fk, fam_i=fam_i, f=f: np.mean([R[k] for k in fams(R, fk, 'b', frac=f)[fam_i]], 0))), flush=True)
print('#### 3. FAMILIES ALONE: base vs + new feature block (T + N)', flush=True)
for fam_i, nm_ in ((0, 'XGB'), (1, 'Cat'), (2, 'NetS'), (3, 'NetS-PLE'), (4, 'NetP')):
    b_ = EV(lambda R, fk, fam_i=fam_i: np.mean([R[k] for k in fams(R, fk, 'b')[fam_i]], 0)); c_ = EV(lambda R, fk, fam_i=fam_i: np.mean([R[k] for k in fams(R, fk, 'c')[fam_i]], 0))
    print(f'  {nm_:9s} base', fm(b_), flush=True); print(f'  {nm_:9s} +T+N', fm(c_, b_), flush=True)
print('#### 3b. ATTRIBUTION (single C0 XGB): +T / +N / +T+N vs base', flush=True)
AT0 = EV(lambda R, fk: R['att_base'])
for an in ('T', 'N', 'TN'): print(f'  single XGB +{an:3s}', fm(EV(lambda R, fk, an=an: R[f'att_{an}']), AT0), flush=True)
print('#### 4. CANDIDATE BLEND (T+N feature block + X01 + C02 + SL6 + PB2 + W) with leave-one-out and add-one ablations; deltas vs mirror s12', flush=True)
FULL = dict(t='c', x01=True, c02=True, sl6=True, pb2=True, w=W1)
FC = EV(BL(**FULL)); print(' FULL candidate                ', fm(FC, M0), flush=True)
for nm_, ch in (('T+N features', dict(t='b')), ('X01', dict(x01=False)), ('C02', dict(c02=False)), ('SL6', dict(sl6=False)), ('PB2', dict(pb2=False)), ('W', dict(w=W0))):
    print(f' FULL minus {nm_:18s}', fm(EV(BL(**dict(FULL, **ch))), M0), '| part of the gain:', ' '.join(f'{k}={FC[k] - v:+.5f}' for k, v in EV(BL(**dict(FULL, **ch))).items()), flush=True)
for nm_, ch in (('T+N features', dict(t='c')), ('X01', dict(t='c', x01=True)), ('C02', dict(t='c', c02=True)), ('SL6', dict(t='c', sl6=True)), ('PB2', dict(t='c', pb2=True)), ('W', dict(w=W1))):
    print(f' mirror plus {nm_:17s}', fm(EV(BL(**ch)), M0), flush=True)
print(' FULL, probability-space averaging', fm(EV(BL(**dict(FULL, prob=True))), M0), flush=True)
print(' mirror, probability-space averaging', fm(EV(BL(prob=True)), M0), flush=True)
print(' FULL at 1.00x rounds (s12 rounds unscaled)', fm(EV(BL(**dict(FULL, frac=1.0))), M0), flush=True)
print('#### 5. PAIR CELLS, mirror vs FULL (cold = post unseen in the fold fit days)', flush=True)
def cells(y, cold, sc):
    tot = int(y.sum()) * int(len(y) - y.sum()); out = []
    for cp in (False, True):
        p = sc[(y == 1) & (cold == cp)]
        for cn in (False, True):
            n = np.sort(sc[(y == 0) & (cold == cn)]); size = len(p) * len(n); cr = (np.searchsorted(n, p, 'left').sum(dtype='float64') + np.searchsorted(n, p, 'right').sum(dtype='float64')) * .5
            out.append(f'{"pc" if cp else "pw"}/{"nc" if cn else "nw"} {size / tot:.3f}:{cr / max(size, 1):.4f}')
    return ' '.join(out)
for fk, nm, m in SPL:
    D_ = R54[fk]; y = D_['y'][m]; cold = D_['sup'][m] == 0
    print(f'  {nm} mirror', cells(y, cold, BL()(D_['R'], fk)[m]), '| FULL', cells(y, cold, BL(**FULL)(D_['R'], fk)[m]), flush=True)
print(f'EXP54 DONE {time.time()-t0_:.0f}s', flush=True)
