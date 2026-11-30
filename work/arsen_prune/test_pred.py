"""Test predictions from the V2-fit model (fit rows [0, 1.15M) only; no refit). Usage: python test_pred.py <name> <kind>
kind in xgb | lgb | cat. Reads cache/ and models/<name>_valid.*, writes predictions/<name>_valtest.npy."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

name, kind = sys.argv[1], sys.argv[2]
sch = json.loads(Path('cache/schema.json').read_text()); allnames = sch['names']
test = np.load('cache/test.npy', mmap_mode='r'); n = len(test)
if kind == 'xgb':
    import xgboost as xgb
    m = xgb.Booster(model_file=f'models/{name}_valid.ubj'); m.set_param({'device': 'cuda'})
    ix = [allnames.index(c) for c in m.feature_names]
    pred = np.concatenate([m.inplace_predict(test[s:s + 65536, ix].copy(order='C')) for s in range(0, n, 65536)])
elif kind == 'lgb':
    import lightgbm as lgb
    m = lgb.Booster(model_file=f'models/{name}_valid.txt'); ix = [allnames.index(c) for c in m.feature_name()]
    pred = np.concatenate([m.predict(test[s:s + 65536, ix], num_threads=8) for s in range(0, n, 65536)])
else:
    from catboost import CatBoostClassifier, Pool
    m = CatBoostClassifier(); m.load_model(f'models/{name}_valid.cbm'); cols = m.feature_names_
    ix = [allnames.index(c) for c in cols]; cats = [c for c in cols if c in sch['maps']]
    out = []
    for s in range(0, n, 131072):
        x = pd.DataFrame(np.asarray(test[s:s + 131072, ix]), columns=cols)
        for c in cats: x[c] = x[c].fillna(-1).astype(np.int32)
        out.append(m.predict_proba(Pool(x, cat_features=cats))[:, 1])
    pred = np.concatenate(out)
assert len(pred) == n and np.isfinite(pred).all()
np.save(f'predictions/{name}_valtest.npy', pred.astype(np.float64))
print('test_pred', name, kind, n, float(pred.mean()), flush=True)
