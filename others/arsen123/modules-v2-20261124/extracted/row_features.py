"""MIT. Row-independent features for ShareChat; no test-fitted statistics."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

EMB = list(range(26,33))+list(range(40,47))
CAT = [2]+list(range(6,15))+[16,17,19,20,21,22,25]
CUTOFF = '2026-10-27 18:00:00'

def embedding(col):
    result=np.full((len(col),32),np.nan,np.float32)
    pos=0
    for ch in col.chunks:
        valid=~ch.is_null().to_numpy(zero_copy_only=False)
        arr=ch.flatten().to_numpy(zero_copy_only=False)
        assert len(arr)==valid.sum()*32
        result[pos+np.flatnonzero(valid)]=arr.reshape(-1,32)
        pos+=len(ch)
    return result

def transform(t, numeric, maps):
    f={c:t[c].to_numpy(zero_copy_only=False).astype(np.float32) for c in numeric}
    for c,m in maps.items():
        f[c]=t[c].to_pandas().map(m).to_numpy(np.float32)
    ts=t['feature1'].to_pandas()
    # Parquet stores milliseconds; pandas preserves that resolution. Converting
    # directly to int64 and dividing by 1e9 would silently shrink time 1000x.
    seconds=ts.to_numpy(dtype='datetime64[ns]').astype(np.int64)/1e9
    f['hour']=ts.dt.hour.to_numpy(np.float32)
    f['minute']=ts.dt.minute.to_numpy(np.float32)
    f['hour_sin']=np.sin(f['hour']*np.pi/12)
    f['hour_cos']=np.cos(f['hour']*np.pi/12)
    for i in [57,58,59]:
        raw=t[f'feature{i}'].to_numpy(zero_copy_only=False).astype(np.float64)
        epoch=np.where(raw>1e11,raw/1000,raw)
        f[f'age_{i}_days']=((seconds-epoch)/86400).astype(np.float32)
    f['missing_numeric']=np.isnan(np.column_stack([f[c] for c in numeric])).sum(1)
    e={i:embedding(t[f'feature{i}']) for i in EMB}
    norms={i:np.linalg.norm(e[i],axis=1) for i in EMB}
    for i in EMB:
        f[f'norm_{i}']=norms[i]
    for a in range(26,33):
        for b in range(40,47):
            dot=np.sum(e[a]*e[b],axis=1)
            f[f'dot_{a}_{b}']=dot
            f[f'cos_{a}_{b}']=dot/(norms[a]*norms[b]+1e-6)
    base=list(f)
    # Scalar columns adjacent to embeddings may be latent model intercepts.
    # Test the hypothesis explicitly; no claim about their masked semantics.
    for a in range(26,33):
        for b in range(40,47):
            f[f'latent_{a}_{b}']=f[f'dot_{a}_{b}']+f[f'feature{a+7}']+f[f'feature{b+7}']
    latent=list(f)
    # Counter ratios use only counters already supplied in the current row.
    # Adjacent blocks of 13 appear to describe different history windows.
    for start,end,denom in [(61,73,60),(74,86,73),(87,99,86),(100,106,99),
                            (155,168,154),(168,181,167),(181,189,180)]:
        d=f[f'feature{denom}']
        for i in range(start,end):
            f[f'rate_{i}_{denom}']=f[f'feature{i}']/(np.abs(d)+1)
    for i in range(60,73):
        f[f'trend_{i}_{i+13}']=f[f'feature{i}']/(np.abs(f[f'feature{i+13}'])+1)
    rich=list(f)
    for i in EMB:
        for j in range(32):
            f[f'emb_{i}_{j}']=e[i][:,j]
    x=np.column_stack(list(f.values())).astype(np.float32)
    x[~np.isfinite(x)]=np.nan
    return x, list(f), {'base':base,'latent':latent,'rich':rich,'raw':list(f)}

def build(data, out):
    data,out=Path(data),Path(out);out.mkdir(parents=True,exist_ok=True)
    pf=pq.ParquetFile(data/'train.parquet')
    numeric=[f.name for f in pf.schema_arrow if (pa.types.is_integer(f.type) or pa.types.is_floating(f.type)) and f.name not in ['id','watched']]
    cats=[f'feature{i}' for i in CAT]
    meta=pq.read_table(data/'train.parquet',columns=['feature1','watched','request_id']).to_pandas()
    fit=meta.feature1<pd.Timestamp(CUTOFF)
    # request_id is used solely to audit the temporal split, not as a predictor.
    assert not set(meta.loc[fit,'request_id']).intersection(meta.loc[~fit,'request_id'])
    meta.drop(columns='request_id').to_parquet(out/'train_meta.parquet',index=False)
    cm=pq.read_table(data/'train.parquet',columns=cats).to_pandas()
    maps={c:{v:j for j,v in enumerate(sorted(cm.loc[fit,c].dropna().unique()))} for c in cats}
    del cm,meta
    for split in ['train','test']:
        pf=pq.ParquetFile(data/f'{split}.parquet');pos=0;mm=None
        for rb in pf.iter_batches(batch_size=32768,columns=numeric+cats+[f'feature{i}' for i in EMB]+['feature1']):
            t=pa.Table.from_batches([rb]);x,names,blocks=transform(t,numeric,maps)
            if mm is None:
                mm=np.lib.format.open_memmap(out/f'{split}.npy',mode='w+',dtype=np.float32,shape=(pf.metadata.num_rows,len(names)))
                one,_,_=transform(t.slice(17,1),numeric,maps)
                np.testing.assert_allclose(one[0],x[17],equal_nan=True,rtol=1e-6)
            mm[pos:pos+len(x)]=x;pos+=len(x)
            if pos%262144==0:print(split,pos,flush=True)
        mm.flush();del mm
        print(split,pos,len(names),'complete',flush=True)
    pq.read_table(data/'test.parquet',columns=['id','feature1']).to_pandas().to_parquet(out/'test_meta.parquet',index=False)
    (out/'schema.json').write_text(json.dumps(dict(names=names,blocks=blocks,numeric=numeric,maps=maps,cutoff=CUTOFF),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',default='/kaggle/input/competitions/sharechat');p.add_argument('--out',default='cache');a=p.parse_args();build(a.data,a.out)
