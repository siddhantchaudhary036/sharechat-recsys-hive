"""MIT. Final prespecified seed/representation ensemble, no fitting."""
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,log_loss
WEIGHTS={'corrected_d5':.21,'corrected_d8':.105,'corrected_cat':.105,
         'tabm_ple':.14,'tabm_ple32':.14,'tabm_rawple':.1,'tabm_raw42':.1,'tabm_raw48':.1}
def run():
    m=pd.read_parquet('cache/train_meta.parquet');v=(m.feature1>='2026-10-27 18:00:00').to_numpy();y=m.watched.to_numpy()[v]
    p=sum(w*np.load(f'predictions/{n}_valid.npy') for n,w in WEIGHTS.items())
    info=dict(weights=WEIGHTS,auc=roc_auc_score(y,p),logloss=log_loss(y,p))
    np.save('predictions/final_candidate_valid.npy',p)
    p=sum(w*np.load(f'predictions/{n}_test.npy') for n,w in WEIGHTS.items())
    ids=pd.read_parquet('cache/test_meta.parquet').id.to_numpy()
    assert len(ids)==1037090 and len(ids)==len(p) and len(np.unique(ids))==len(ids)
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    path=Path('predictions/final_candidate.csv');pd.DataFrame({'id':ids,'watched':p}).to_csv(path,index=False)
    np.save('predictions/final_candidate_test.npy',p)
    info.update(file=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=len(ids))
    Path('artifacts/final_candidate_result.json').write_text(json.dumps(info,indent=2));print(json.dumps(info,indent=2))
if __name__=='__main__':run()
