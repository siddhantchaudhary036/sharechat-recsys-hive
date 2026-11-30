import sys, numpy as np, pyarrow.parquet as pq, pandas as pd
from sklearn.metrics import roc_auc_score as auc
pf=pq.ParquetFile(sys.argv[1])
cols=['watched','feature1','feature23','feature418']+[f'feature{i}' for i in range(26,54)]
t=pf.read(columns=cols).to_pandas().sample(n=300000,random_state=1)
y=t.watched.values
def mat(c):
    out=np.full((len(t),32),np.nan,np.float32); v=t[c].values
    for k,x in enumerate(v):
        if x is not None and not isinstance(x,float): out[k]=x
    return out
U=[mat(f'feature{i}') for i in range(26,33)]; V=[mat(f'feature{i}') for i in range(40,47)]
def a(x,m=None):
    x=np.asarray(x,float); mm=np.isfinite(x) if m is None else (m&np.isfinite(x))
    r=auc(y[mm],x[mm]); return round(max(r,1-r),3)
M=np.zeros((7,7))
for i in range(7):
  for j in range(7): M[i,j]=a(np.sum(U[i]*V[j],1))
print('dot AUC matrix rows=user feature26..32, cols=video feature40..46'); print(pd.DataFrame(M,index=range(26,33),columns=range(40,47)))
ts=pd.to_datetime(t.feature1); early=(ts<ts.quantile(.5)).values
nu=[np.linalg.norm(u,axis=1) for u in U]; nv=[np.linalg.norm(v,axis=1) for v in V]
for (i,j) in [(6,3),(4,6),(5,4),(3,5),(2,2)]:
    d=np.sum(U[i]*V[j],1); c=d/(nu[i]*nv[j]+1e-6)
    lat=d+t[f'feature{26+i+7}'].values+t[f'feature{40+j+7}'].values
    print(f'u{26+i} v{40+j}: dot {a(d)} cos {a(c)} latent {a(lat)} | early {a(d,early)} late {a(d,~early)} | corr w/ f418 {np.corrcoef(np.nan_to_num(d),np.nan_to_num(t.feature418.values))[0,1]:.3f} | norm_v {a(nv[j])}')
# conditional: AUC of top cross dot within feature418 quintiles
q=pd.qcut(t.feature418.rank(method='first'),5,labels=False).values
d=np.sum(U[6]*V[3],1)
print('u32.v43 AUC within f418 quintiles:',[a(d,q==k) for k in range(5)], ' f418 within-quintile:',[a(t.feature418.values,q==k) for k in range(5)])
