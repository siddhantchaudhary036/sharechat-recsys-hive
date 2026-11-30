"""MIT. Fixed pointwise probability blend; no test-dependent transformations."""
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,log_loss

WEIGHTS={'corrected_d5':.3,'corrected_d8':.15,'corrected_cat':.15,'tabm_ple':.2,'tabm_ple32':.2}

def run():
    meta=pd.read_parquet('cache/train_meta.parquet');valid=(meta.feature1>='2026-10-27 18:00:00').to_numpy()
    y=meta.watched.to_numpy()[valid]
    pred=sum(w*np.load(f'predictions/{n}_valid.npy') for n,w in WEIGHTS.items())
    info=dict(weights=WEIGHTS,validation_auc=roc_auc_score(y,pred),validation_logloss=log_loss(y,pred),
              evaluation='temporal tuning holdout, not untouched confirmation')
    np.save('predictions/tabm_blend_valid.npy',pred)
    pred=sum(w*np.load(f'predictions/{n}_test.npy') for n,w in WEIGHTS.items())
    ids=pd.read_parquet('cache/test_meta.parquet').id.to_numpy()
    assert len(ids)==len(pred) and len(np.unique(ids))==len(ids)
    assert np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
    path=Path('predictions/tabm_blend.csv');pd.DataFrame({'id':ids,'watched':pred}).to_csv(path,index=False)
    np.save('predictions/tabm_blend_test.npy',pred)
    info.update(file=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=len(pred))
    Path('artifacts/tabm_blend_result.json').write_text(json.dumps(info,indent=2));print(json.dumps(info,indent=2))
if __name__=='__main__':run()
