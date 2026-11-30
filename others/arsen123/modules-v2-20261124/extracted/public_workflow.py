"""MIT. Memory-bounded, genuine temporal validation for the public notebook.

Only aggregate metrics and invented examples are returned; never record-level
competition data, labels, fitted maps, predictions or weights.
"""
import gc
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.metrics import roc_auc_score, log_loss
from row_features import transform, EMB, CAT

CUTOFF='2026-10-27 18:00:00'

def load_sample(data, fit_rows=160000, valid_rows=80000):
    """Fixed uniform samples inside two disjoint chronological partitions."""
    path=Path(data)/'train.parquet';pf=pq.ParquetFile(path)
    meta=pq.read_table(path,columns=['feature1','watched','request_id']).to_pandas()
    fit=(meta.feature1<CUTOFF).to_numpy()
    assert not set(meta.request_id[fit]).intersection(meta.request_id[~fit])
    rng=np.random.default_rng(23)
    fi=np.sort(rng.choice(np.flatnonzero(fit),min(fit_rows,int(fit.sum())),replace=False))
    vi=np.sort(rng.choice(np.flatnonzero(~fit),min(valid_rows,int((~fit).sum())),replace=False))
    chosen=np.sort(np.r_[fi,vi]);parts=[];offset=0
    for batch in pf.iter_batches(batch_size=32768):
        lo,hi=np.searchsorted(chosen,[offset,offset+len(batch)])
        if hi>lo:parts.append(pa.Table.from_batches([batch]).take(pa.array(chosen[lo:hi]-offset)))
        offset+=len(batch)
    table=pa.concat_tables(parts);del parts;gc.collect()
    numeric=[f.name for f in table.schema if (pa.types.is_integer(f.type) or pa.types.is_floating(f.type)) and f.name not in ['id','watched']]
    smeta=table.select(['feature1','watched']).to_pandas();sf=(smeta.feature1<CUTOFF).to_numpy()
    cats=[f'feature{i}' for i in CAT if i!=2]
    maps={c:{v:j for j,v in enumerate(sorted(table[c].to_pandas()[sf].dropna().unique()))} for c in cats}
    x,names,blocks=transform(table,numeric,maps)
    # No identifiers or absolute date values are included in model features.
    keep=[i for i,n in enumerate(names) if n in blocks['rich'] and n not in ['feature57','feature58','feature59']]
    x=x[:,keep].copy();names=[names[i] for i in keep]
    numeric_ix=[i for i,n in enumerate(names) if n in numeric and n not in ['feature57','feature58','feature59']]
    checks=dict(total_train_rows=len(meta),fit_rows=int(fit.sum()),valid_rows=int((~fit).sum()),
                sampled_fit_rows=int(sf.sum()),sampled_valid_rows=int((~sf).sum()),cutoff=CUTOFF,
                request_overlap=0,raw_embedding_columns=len(EMB),engineered_features=len(names),
                fit_watch_rate=float(meta.watched[fit].mean()),valid_watch_rate=float(meta.watched[~fit].mean()))
    del meta,table;gc.collect()
    return dict(x=x,names=names,numeric_ix=numeric_ix,fit=sf,y=smeta.watched.to_numpy(),checks=checks)

def evaluate(sample):
    """No fitting: audit fixed row-local score hypotheses on future rows."""
    x,y,fit=sample['x'],sample['y'],sample['fit'];rows=[]
    for label,name in [('Provided scalar score','feature53'),('Embedding dot product','dot_30_46'),('Dot plus adjacent scalar biases','latent_30_46')]:
        pred=np.nan_to_num(x[~fit,sample['names'].index(name)],nan=-100.)
        rows.append(dict(model=label,split='Sampled final-24h geometry diagnostic',ROC_AUC=roc_auc_score(y[~fit],pred),features=name))
    return pd.DataFrame(rows),None

def invented_example():
    """Synthetic geometry score, explicitly not a calibrated watch probability."""
    u=np.array([.2,-.1,.3,0.],dtype=np.float32)
    v=np.array([.4,.2,.1,-.3],dtype=np.float32)
    def score(a,b):return (a*b).sum(axis=-1)-1.-2.
    single=score(u,v);batch=score(np.repeat(u[None],7,0),np.repeat(v[None],7,0))
    np.testing.assert_allclose(batch,single)
    return dict(input_kind='invented 4D illustration, not competition data',user_vector=u.tolist(),
                post_vector=v.tolist(),biases=[-1.,-2.],dot_product=float(u@v),
                uncalibrated_geometry_score=float(single),batch_invariant=True)
