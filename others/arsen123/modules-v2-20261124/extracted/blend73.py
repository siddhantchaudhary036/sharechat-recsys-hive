"""MIT. Fixed pointwise probability mean selected on temporal validation."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,log_loss
WEIGHTS={'shallow4':.2,'finebins':.1,'rich73':.4,'raw73':.2,'cat73':.1}

def main():
    m=pd.read_parquet('cache/train_meta.parquet');v=m.feature1>='2026-10-27 18:00:00'
    p=sum(w*np.load(f'predictions/{n}_valid.npy').astype(np.float64) for n,w in WEIGHTS.items())
    t=sum(w*np.load(f'predictions/{n}_test.npy').astype(np.float64) for n,w in WEIGHTS.items())
    ids=pd.read_parquet('cache/test_meta.parquet').id.to_numpy()
    assert len(t)==len(ids) and len(np.unique(ids))==len(ids)
    assert np.isfinite(t).all() and ((t>=0)&(t<=1)).all()
    path=Path('predictions/ensemble73.csv');pd.DataFrame({'id':ids,'watched':t}).to_csv(path,index=False)
    np.save('predictions/ensemble73_valid.npy',p);np.save('predictions/ensemble73_test.npy',t)
    result=dict(weights=WEIGHTS,auc=roc_auc_score(m.watched[v],p),logloss=log_loss(m.watched[v],p),rows=len(t),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    Path('artifacts/ensemble73.json').write_text(json.dumps(result,indent=2));print(result)

if __name__=='__main__':main()
