import sys; sys.argv=['x']
import numpy as np, importlib.util
from sklearn.metrics import roc_auc_score as A
spec=importlib.util.spec_from_file_location('c','work/merge/caruana.py')
# reuse loaders without rerunning Caruana: exec only the top part
src=open('work/merge/caruana.py').read().split('out = {')[0]
g={'__file__':'work/merge/caruana.py'}; exec(src,g)
P,y,N,blend=g['P'],g['y'],g['N'],g['blend']
L=['xgb','cb','nn','tf']
cands={'xgb only':{'xgb':1},'xgb+nn 50/50':{'xgb':1,'nn':1},'equal 4':{l:1 for l in L},
       'caruana final':{'xgb':.5,'nn':.306,'cb':.139,'tf':.056},'H2-picked (K3 block)':{'xgb':.31,'cb':.27,'nn':.35,'tf':.08}}
# held-out block V2 rows split into 4 consecutive time slices (latest = closest to test)
p=P['V2']; yv=y[1_150_000:]; n=len(yv); cuts=np.linspace(0,n,5).astype(int)
print('V2 valid rows split into 4 time slices (~3h each); AUC per slice')
print(f"{'blend':24s}"+''.join(f'  slice{i+1}' for i in range(4))+'   all')
for k,w in cands.items():
    z=blend(p,w); r=[A(yv[a:b],z[a:b]) for a,b in zip(cuts[:-1],cuts[1:])]
    print(f'{k:24s}'+''.join(f'  {x:.5f}' for x in r)+f'  {A(yv,z):.5f}')
# leave-one-leg-out on all folds with final weights
print('\nleave-one-leg-out (final weights renormalised), 4-fold mean:')
fw=cands['caruana final']; base=np.mean([A(y[s:],blend(P[f],fw)) for f,s in zip(g['FOLDS'],g['START'].values())])
for l in L:
    w={k:v for k,v in fw.items() if k!=l}
    m=np.mean([A(y[s:],blend(P[f],w)) for f,s in zip(g['FOLDS'],g['START'].values())]); print(f'  drop {l}: {m:.5f} ({m-base:+.5f})')
print(f'  full blend: {base:.5f}')
