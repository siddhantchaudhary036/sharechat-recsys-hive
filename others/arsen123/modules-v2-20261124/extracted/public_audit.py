"""MIT. Small executable audit of row-local geometry and train-only calibration.

This is a teaching baseline, NOT the submitted five-model ensemble. It keeps
competition records and generated CSVs in a temporary directory, never outputs.
"""
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import expit
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss
from row_features import embedding

CUTOFF='2026-10-27 18:00:00'
COLS=['feature30','feature46','feature37','feature53']

def transform(table):
    dot=np.sum(embedding(table['feature30'])*embedding(table['feature46']),axis=1)
    b1=table['feature37'].to_numpy().astype(np.float32)
    b2=table['feature53'].to_numpy().astype(np.float32)
    return np.column_stack([b2,dot,dot+b1+b2])

def load(data):
    path=Path(data)/'train.parquet'
    meta=pq.read_table(path,columns=['feature1','watched']).to_pandas()
    before=(meta.feature1<CUTOFF).to_numpy();rng=np.random.default_rng(23)
    fi=rng.choice(np.flatnonzero(before),160000,replace=False)
    vi=rng.choice(np.flatnonzero(~before),80000,replace=False)
    indices=np.sort(np.r_[fi,vi]);chunks=[];offset=0
    for batch in pq.ParquetFile(path).iter_batches(columns=COLS,batch_size=32768):
        lo,hi=np.searchsorted(indices,[offset,offset+len(batch)])
        if hi>lo:
            table=pa.Table.from_batches([batch]).take(pa.array(indices[lo:hi]-offset))
            chunks.append(transform(table))
        offset+=len(batch)
    x=np.concatenate(chunks)
    return x,meta.watched.to_numpy()[indices],before[indices],dict(train_rows=len(meta),fit_rows=int(before.sum()),validation_rows=int((~before).sum()),sampled_fit=160000,sampled_validation=80000,cutoff=CUTOFF)

def evaluate(x,y,fit):
    rows=[];models={}
    for name,columns in [('Scalar baseline',[0]),('Geometry plus biases',[0,1,2])]:
        model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=1,max_iter=300,random_state=23))
        model.fit(x[fit][:,columns],y[fit]);p=model.predict_proba(x[~fit][:,columns])[:,1]
        rows.append(dict(model=name,split='80k sampled final-24h rows',ROC_AUC=roc_auc_score(y[~fit],p),Log_loss=log_loss(y[~fit],p)))
        models[name]=(model,columns)
    return pd.DataFrame(rows),models

def invented(models):
    # Invented 32D embeddings, not an anonymized competition row.
    u=np.zeros(32,np.float32);v=u.copy();u[:4]=[.2,-.1,.3,0];v[:4]=[.4,.2,.1,-.3]
    b1,b2=-1.,-2.;dot=float(u@v);x=np.array([[b2,dot,dot+b1+b2]])
    result={'input':'invented vectors; remaining 28 coordinates are zero','u_first4':u[:4].tolist(),'v_first4':v[:4].tolist(),'biases':[b1,b2],'dot_product':dot}
    for name,(model,cols) in models.items():result[name+' probability']=float(model.predict_proba(x[:,cols])[0,1])
    return result

def submission_audit(data,models):
    model,cols=models['Geometry plus biases'];count=0;lo=1.;hi=0.
    with tempfile.TemporaryDirectory(prefix='sharechat-audit-') as temp:
        path=Path(temp)/'submission.csv'
        for batch in pq.ParquetFile(Path(data)/'test.parquet').iter_batches(columns=['id']+COLS,batch_size=32768):
            table=pa.Table.from_batches([batch]);x=transform(table);p=model.predict_proba(x[:,cols])[:,1]
            if not count:
                one=transform(table.slice(17,1))
                np.testing.assert_allclose(model.predict_proba(one[:,cols])[0,1],p[17],rtol=1e-10)
                np.testing.assert_allclose(model.predict_proba(x[:100][::-1][:,cols])[:,1],p[:100][::-1],rtol=1e-10)
            assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
            pd.DataFrame({'id':table['id'].to_numpy(),'watched':p}).to_csv(path,index=False,header=(count==0),mode='w' if count==0 else 'a')
            count+=len(p);lo=min(lo,float(p.min()));hi=max(hi,float(p.max()))
        frame=pd.read_csv(path);assert list(frame)==['id','watched'] and frame.id.is_unique and len(frame)==count
        assert count==pq.ParquetFile(Path(data)/'test.parquet').metadata.num_rows
        # Temporary file is deliberately deleted: competition-derived predictions
        # must not become a publicly downloadable notebook output.
    return dict(rows=count,columns=['id','watched'],minimum_probability=lo,maximum_probability=hi,batch_and_order_invariance=True,temporary_csv_verified_and_deleted=True,model='teaching baseline, not submitted ensemble')
