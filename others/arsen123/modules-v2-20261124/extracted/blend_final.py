"""MIT. Equal-weight five-model mean, adding compact feature-selected TabM-mini."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,log_loss
from blend_mini import NAMES

def run():
    names=NAMES+['minitop250']
    meta=pd.read_parquet('cache/train_meta.parquet');v=meta.feature1>='2026-10-27 18:00:00'
    y=meta.watched[v].to_numpy();h=(meta.feature1[v]>='2026-10-28 06:00:00').to_numpy()
    vp=np.mean([np.load(f'predictions/{n}_valid.npy').astype(np.float64) for n in names],axis=0)
    tp=np.mean([np.load(f'predictions/{n}_test.npy').astype(np.float64) for n in names],axis=0)
    ids=pd.read_parquet('cache/test_meta.parquet').id.to_numpy()
    assert len(tp)==len(ids)==len(np.unique(ids)) and np.isfinite(tp).all() and ((tp>=0)&(tp<=1)).all()
    path=Path('predictions/mini_five.csv');pd.DataFrame({'id':ids,'watched':tp}).to_csv(path,index=False)
    np.save('predictions/mini_five_valid.npy',vp)
    result=dict(models=names,weights=[.2]*5,auc=roc_auc_score(y,vp),logloss=log_loss(y,vp),half_auc=[roc_auc_score(y[s],vp[s]) for s in [~h,h]],rows=len(tp),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    Path('artifacts/mini_five.json').write_text(json.dumps(result,indent=2));print(result)

if __name__=='__main__':run()
