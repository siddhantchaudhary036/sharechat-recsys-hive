"""MIT. Fixed four-model probability mean; validation and submission audits."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,log_loss

NAMES=['d3_101','lgb31ord','mini101','miniraw101']

def run():
    meta=pd.read_parquet('cache/train_meta.parquet');valid=meta.feature1>='2026-10-27 18:00:00'
    y=meta.watched[valid].to_numpy();h=(meta.feature1[valid]>='2026-10-28 06:00:00').to_numpy()
    vp=np.mean([np.load(f'predictions/{n}_valid.npy').astype(np.float64) for n in NAMES],axis=0)
    tp=np.mean([np.load(f'predictions/{n}_test.npy').astype(np.float64) for n in NAMES],axis=0)
    ids=pd.read_parquet('cache/test_meta.parquet').id.to_numpy()
    assert len(tp)==len(ids)==len(np.unique(ids))
    assert np.isfinite(tp).all() and ((tp>=0)&(tp<=1)).all()
    path=Path('predictions/mini_four.csv');pd.DataFrame({'id':ids,'watched':tp}).to_csv(path,index=False)
    np.save('predictions/mini_four_valid.npy',vp)
    result=dict(models=NAMES,weights=[.25]*4,auc=roc_auc_score(y,vp),logloss=log_loss(y,vp),half_auc=[roc_auc_score(y[h0],vp[h0]) for h0 in [~h,h]],
                rows=len(tp),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    early=(meta.feature1>='2026-10-26 18:00:00')&(meta.feature1<'2026-10-27 18:00:00')
    if Path('predictions/mini_early_valid.npy').exists():
        pe=(np.load('predictions/d3_early_valid.npy')+np.load('predictions/mini_early_valid.npy'))/2
        result['earlier_two_model_auc']=roc_auc_score(meta.watched[early],pe)
    Path('artifacts/mini_four.json').write_text(json.dumps(result,indent=2));print(result)

if __name__=='__main__':run()
