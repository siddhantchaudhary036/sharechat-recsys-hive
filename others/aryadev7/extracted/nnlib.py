import torch, torch.nn as nn, math
dev = 'cuda' if torch.cuda.is_available() else 'cpu'


def tfm_inplace(X, stats=None, blk=64):
    """signed-log, standardize, clip, nan->0; in place, column blocks (low peak memory)."""
    out_stats = []
    for k, j in enumerate(range(0, X.shape[1], blk)):
        b = X[:, j:j + blk]
        b = np.sign(b) * np.log1p(np.abs(b))
        if stats is None:
            mu = np.nanmean(b, 0); sd = np.nanstd(b, 0) + 1e-6; out_stats.append((mu, sd))
        else:
            mu, sd = stats[k]
        X[:, j:j + blk] = np.nan_to_num(np.clip((b - mu) / sd, -5, 5), nan=0.0)
    return out_stats if stats is None else stats


def raw_emb_all(path):
    pf = pq.ParquetFile(path); n = pf.metadata.num_rows
    out = np.empty((n, 14 * 32), np.float32)
    for k, c in enumerate(EA + EB):
        m = _emb(pf, c, n); out[:, 32 * k:32 * (k + 1)] = np.nan_to_num(m, nan=0.0); del m
    return out


class NetS(nn.Module):
    def __init__(s, nnum, hid=(512, 256), drop=0.2, tdim=128):
        super().__init__()
        s.ua = nn.Sequential(nn.Linear(224, tdim), nn.SiLU(), nn.Linear(tdim, tdim)); s.pb = nn.Sequential(nn.Linear(224, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        d0 = nnum + 3 * tdim; s.bn0 = nn.BatchNorm1d(d0)
        layers, d = [], d0
        for h in hid:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(drop)]; d = h
        s.mlp = nn.Sequential(*layers); s.out = nn.Linear(d, 1)

    def forward(s, xn, xe):
        u = s.ua(xe[:, :224]); p = s.pb(xe[:, 224:])
        return s.out(s.mlp(s.bn0(torch.cat([xn, u, p, u * p], 1)))).squeeze(1)


def train_nn(NUM, EM, y, cfg, epochs, lr, seed, bs=4096, wd=1e-5):
    torch.manual_seed(seed); np.random.seed(seed)
    m = NetS(NUM.shape[1], **cfg).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    n = len(y); sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * math.ceil(n / bs), pct_start=0.1)
    lossf = nn.BCEWithLogitsLoss(); tn = torch.from_numpy
    for ep in range(epochs):
        m.train(); perm = np.random.permutation(n)
        for i in range(0, n, bs):
            b = np.sort(perm[i:i + bs])
            loss = lossf(m(tn(NUM[b]).to(dev), tn(EM[b]).to(dev)), tn(y[b].astype(np.float32)).to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return m


@torch.no_grad()
def pred_nn(m, NUM, EM, bs=16384):
    m.eval(); out = []
    for i in range(0, len(NUM), bs):
        out.append(torch.sigmoid(m(torch.from_numpy(NUM[i:i + bs]).to(dev), torch.from_numpy(EM[i:i + bs]).to(dev))).cpu().numpy())
    return np.concatenate(out)
