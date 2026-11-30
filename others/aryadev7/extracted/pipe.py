import glob, gc, os, time, numpy as np, polars as pl, pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
TR = glob.glob('/kaggle/input/**/train.parquet', recursive=True)[0]
TE = glob.glob('/kaggle/input/**/test.parquet', recursive=True)[0]
CACHE = '/kaggle/temp/'; os.makedirs(CACHE, exist_ok=True)
T = 'feature1'
_sch = pq.ParquetFile(TR).schema_arrow
LIST = [f.name for f in _sch if 'list' in str(f.type)]
STR = [f.name for f in _sch if str(f.type) in ('string', 'large_string', 'string_view')]
DROPS = {'request_id', 'feature2', 'feature4', 'feature15'}
HI = ['feature5', 'feature18', 'feature24', 'feature23']
LO = [c for c in STR if c not in DROPS and c not in HI]
NUMC = [f.name for f in _sch if f.name not in LIST and f.name not in STR and f.name not in ('watched', T)]
EA = [f'feature{i}' for i in range(26, 33)]; EB = [f'feature{i}' for i in range(40, 47)]
M = 30.0


def load_meta(path, train):
    cols = [T, 'feature3'] + [c for c in STR if c not in DROPS] + (['watched'] if train else ['id'])
    return pl.read_parquet(path, columns=cols).with_columns(pl.col(T).dt.date().alias('_day'),
                                                            pl.col('feature3').cast(pl.String).alias('f3s'))


def load_num(path, name):
    fn = CACHE + name + '_num.npy'
    if os.path.exists(fn):
        return np.load(fn, mmap_mode='r')
    pf = pq.ParquetFile(path); n = pf.metadata.num_rows
    out = np.lib.format.open_memmap(fn, mode='w+', dtype=np.float32, shape=(n, len(NUMC)))
    off = 0
    for i in range(pf.metadata.num_row_groups):
        a = pl.from_arrow(pf.read_row_group(i, columns=NUMC)).select(pl.all().cast(pl.Float32)).to_numpy()
        out[off:off + len(a)] = a; off += len(a); del a
    out.flush(); del out; gc.collect()
    return np.load(fn, mmap_mode='r')


def _emb(pf, c, n):
    arr = pf.read(columns=[c]).column(0).combine_chunks()
    m = np.full((n, 32), np.nan, dtype=np.float32)
    m[np.asarray(arr.is_valid())] = np.asarray(arr.flatten(), dtype=np.float32).reshape(-1, 32)
    return m


def load_emb(path, name):
    fn = CACHE + name + '_emb.npy'
    names = [f'xcos{i}{j}' for i in range(7) for j in range(7)] + [f'xdot{i}{j}' for i in range(7) for j in range(7)] \
        + [f'na{i}' for i in range(7)] + [f'nb{i}' for i in range(7)]
    if os.path.exists(fn):
        return np.load(fn, mmap_mode='r'), names
    pf = pq.ParquetFile(path); n = pf.metadata.num_rows
    A = [_emb(pf, c, n) for c in EA]; B = [_emb(pf, c, n) for c in EB]
    na = [np.linalg.norm(a, axis=1) for a in A]; nb = [np.linalg.norm(b, axis=1) for b in B]
    cols = []
    dots = [[(A[i] * B[j]).sum(1) for j in range(7)] for i in range(7)]
    cols += [dots[i][j] / (na[i] * nb[j] + 1e-9) for i in range(7) for j in range(7)]
    cols += [dots[i][j] for i in range(7) for j in range(7)]
    cols += na + nb
    E = np.stack(cols, 1).astype(np.float32)
    np.save(fn, E); del A, B, E; gc.collect()
    return np.load(fn, mmap_mode='r'), names


def cat_maps(df):
    return {c: df.group_by(c).len().drop_nulls(c).filter(pl.col('len') >= 20).sort('len', descending=True)
            .with_row_index('code').select(c, pl.col('code').cast(pl.Int32).alias(c + '_cat')) for c in LO}


def te_block(d, s, keys, lodo):
    """Target-encode keys of frame d with label stats from frame s (train only).
    lodo=True: d is s; each row's stats exclude its own day (mimics unseen future day)."""
    prior = float(s['watched'].mean())
    d = d.with_row_index('_ri')
    out = []
    for c in keys:
        if lodo:
            per = d.group_by(c, '_day').agg(pl.len().alias('dn'), pl.col('watched').sum().alias('ds')).drop_nulls(c)
            tot = per.group_by(c).agg(pl.col('dn').sum().alias('n'), pl.col('ds').sum().alias('s'))
            dayrows = d.group_by('_day').len().rename({'len': 'drows'})
            e = (d.select('_ri', c, '_day').join(tot, on=c, how='left').join(per, on=[c, '_day'], how='left')
                 .join(dayrows, on='_day', how='left')
                 .with_columns((pl.col('s').fill_null(0) - pl.col('ds').fill_null(0)).alias('_s'),
                               (pl.col('n').fill_null(0) - pl.col('dn').fill_null(0)).alias('_n'),
                               (d.height - pl.col('drows')).alias('_rows')))
        else:
            st = s.group_by(c).agg(pl.len().alias('_n'), pl.col('watched').sum().alias('_s')).drop_nulls(c)
            e = (d.select('_ri', c).join(st, on=c, how='left')
                 .with_columns(pl.col('_n').fill_null(0), pl.col('_s').fill_null(0), pl.lit(s.height).alias('_rows')))
        out.append(e.sort('_ri').select(((pl.col('_s') + prior * M) / (pl.col('_n') + M)).cast(pl.Float32).alias(c + '_te'),
                                        (pl.col('_n') * 1e6 / pl.col('_rows')).cast(pl.Float32).alias(c + '_cnt')))
    return pl.concat(out, how='horizontal')


PAIRS = [('feature18', c) for c in LO] + [('feature23', c) for c in LO] + [('feature18', 'f3s'), ('feature23', 'f3s')]


def add_cross(df):
    return df.with_columns([pl.concat_str([pl.col(a), pl.col(b)], separator='|').alias(f'{a}X{b}') for a, b in PAIRS])


def enc(d, s, maps, lodo, cross=True):
    """categorical codes + ID target encodings (+ cross TEs) for frame d using stats from s."""
    parts = [d.select([pl.col(c).cast(pl.String) for c in LO]).with_row_index('_ri')]
    cat = parts[0]
    for c, mp in maps.items():
        cat = cat.join(mp, on=c, how='left')
    cat = cat.sort('_ri').select([pl.col(c + '_cat').cast(pl.Float32) for c in maps])
    keys = HI + ([f'{a}X{b}' for a, b in PAIRS] if cross else [])
    dd = add_cross(d) if cross else d
    ss = dd if lodo else (add_cross(s) if cross else s)
    t = te_block(dd.select(keys + ['_day'] + (['watched'] if lodo else [])), ss, keys, lodo)
    e = pl.concat([cat, t], how='horizontal')
    return e.to_numpy().astype(np.float32), e.columns


t0 = time.time()
mtr = load_meta(TR, True); NUM_tr = load_num(TR, 'tr'); E_tr, ENAMES = load_emb(TR, 'tr')
DAYS = sorted(mtr['_day'].unique().to_list())
print('pipe loaded', mtr.shape, NUM_tr.shape, E_tr.shape, f'{time.time()-t0:.0f}s')
