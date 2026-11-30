"""MIT. Equal-weight pointwise probability mean of nine row-independent models.

Equal weights were kept because, on the held-out second half of the validation
day, they matched or beat weights tuned greedily on the first half.
"""
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, log_loss

MODELS = ['shallow4', 'finebins', 'd5s7', 'd8raw', 'cat73', 'rich73', 'rich11', 'raw73', 'qraw23']

def main():
    m = pd.read_parquet('cache/train_meta.parquet'); v = (m.feature1 >= '2026-10-27 18:00:00').to_numpy()
    y = m.watched.to_numpy()[v]
    pv = np.mean([np.load(f'predictions/{n}_valid.npy').astype(np.float64) for n in MODELS], 0)
    pt = np.mean([np.load(f'predictions/{n}_test.npy').astype(np.float64) for n in MODELS], 0)
    ids = pd.read_parquet('cache/test_meta.parquet').id.to_numpy()
    assert len(pt) == len(ids) == len(np.unique(ids)) and np.isfinite(pt).all() and ((pt >= 0) & (pt <= 1)).all()
    path = Path('predictions/ensemble_v9.csv'); pd.DataFrame({'id': ids, 'watched': pt}).to_csv(path, index=False)
    half = (m.feature1[v] >= pd.Timestamp('2026-10-28 06:00:00')).to_numpy()
    res = dict(models=MODELS, auc=roc_auc_score(y, pv), logloss=log_loss(y, pv),
               half_auc=[roc_auc_score(y[~half], pv[~half]), roc_auc_score(y[half], pv[half])],
               per_model={n: roc_auc_score(y, np.load(f'predictions/{n}_valid.npy')) for n in MODELS},
               rows=len(pt), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    Path('artifacts/ensemble_v9.json').write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))

if __name__ == '__main__': main()
