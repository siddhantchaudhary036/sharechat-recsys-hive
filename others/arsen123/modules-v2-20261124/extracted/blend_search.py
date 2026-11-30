"""MIT. Coarse non-negative blend search on the temporal validation day.

Weights are selected on the first 12h of the validation day and checked on the
second 12h, then reported on the full day. Probability averaging is pointwise,
so the blended model stays row-independent.
"""
import itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.optimize import minimize
from scipy.special import logit, expit

names = sys.argv[1].split(',')
m = pd.read_parquet('cache/train_meta.parquet'); v = (m.feature1 >= '2026-10-27 18:00:00').to_numpy()
y = m.watched.to_numpy()[v]; t = m.feature1[v]
half = (t >= pd.Timestamp('2026-10-28 06:00:00')).to_numpy()
P = np.column_stack([np.load(f'predictions/{n}_valid.npy').astype(np.float64) for n in names])
L = logit(np.clip(P, 1e-7, 1 - 1e-7))
for n, c in zip(names, P.T):
    print(f'{n:12s} {roc_auc_score(y, c):.6f}')

def auc(w, idx=slice(None), space='prob'):
    w = np.asarray(w) / np.sum(w)
    s = (P if space == 'prob' else L) @ w
    return roc_auc_score(y[idx], s[idx])

eq = np.ones(len(names))
print('equal prob', auc(eq), 'equal logit', auc(eq, space='logit'))
# Greedy forward selection with replacement (Caruana), step 1/20, on first half only.
counts = np.zeros(len(names)); best = -1
for step in range(40):
    cand = []
    for j in range(len(names)):
        c = counts.copy(); c[j] += 1
        cand.append(auc(c, ~half))
    j = int(np.argmax(cand))
    if cand[j] <= best + 1e-6 and step > 5: break
    counts[j] += 1; best = cand[j]
w = counts / counts.sum()
res = dict(names=names, weights=dict(zip(names, w.round(4).tolist())),
           first_half=auc(w, ~half), second_half=auc(w, half), full=auc(w),
           full_logit=auc(w, space='logit'),
           eq_second_half=auc(eq, half), eq_full=auc(eq))
print(json.dumps(res, indent=1))
Path('artifacts').mkdir(exist_ok=True)
Path(f'artifacts/blend_search_{len(names)}.json').write_text(json.dumps(res, indent=1))
