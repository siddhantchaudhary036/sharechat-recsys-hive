import sys, numpy as np, pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from fractions import Fraction
p = sys.argv[1]
pf = pq.ParquetFile(p)
print("row groups", pf.num_row_groups, "label col?", [c for c in pf.schema_arrow.names if not c.startswith('feature')][:5])
lab = [c for c in pf.schema_arrow.names if not c.startswith('feature') and c!='request_id'][0]
cols = [f'feature{i}' for i in (396,397,398,399,424,425,426,427,418,419,330,586,606,23)] + [lab]
n = pf.num_row_groups
rgs = sorted(set(np.linspace(0, n-1, 6).astype(int)))
t = pf.read_row_groups(rgs, columns=cols).to_pandas()
y = t[lab].values.astype(int); print("rows", len(t), "pos", y.mean())
def auc(x):
    m = ~np.isnan(x)
    a = roc_auc_score(y[m], x[m]); return max(a, 1-a)
for a,b in [(399,427),(398,426),(397,425),(396,424),(586,606)]:
    A=t[f'feature{a}'].values.astype(float); B=t[f'feature{b}'].values.astype(float)
    d=A-B; r=np.log1p(np.clip(A,0,None))-np.log1p(np.clip(B,0,None))
    print(a,b,"r=%.3f"%np.corrcoef(np.nan_to_num(A),np.nan_to_num(B))[0,1],"aucA %.3f aucB %.3f diff %.3f logdiff %.3f"%(auc(A),auc(B),auc(d),auc(r)),
          "frac a>=b %.4f"%np.mean(A[~np.isnan(d)]>=B[~np.isnan(d)]), "corr(diff,418) %.3f"%np.corrcoef(np.nan_to_num(d),np.nan_to_num(t.feature418.values))[0,1])
    # conditional AUC of diff within deciles of 418 (does it add beyond strongest feature?)
    f=t.feature418.values.astype(float); q=np.nanquantile(f,np.linspace(0,1,11)); idx=np.digitize(f,q[1:-1])
    s=[];w=[]
    for k in range(10):
        m=(idx==k)&~np.isnan(d)
        if y[m].sum()>20 and (1-y[m]).sum()>20: s.append(roc_auc_score(y[m],d[m])); w.append(m.sum())
    print("   within-418-decile AUC of diff (weighted, raw dir) %.3f"%np.average(s,weights=w))
# dominant author split
dom = t.feature23.value_counts().index[0]
md = (t.feature23==dom).values
d=(t.feature399-t.feature427).values.astype(float)
for nm,m in [("dom",md),("rest",~md)]:
    mm=m&~np.isnan(d); print("diff399-427 AUC",nm,"%.3f"%roc_auc_score(y[mm],d[mm]))
# rational check
for c in ('feature330','feature399','feature418'):
    x=t[c].dropna().values[:20000]
    x=x[(x>0)&(x<1)]
    dens=[Fraction(float(v)).limit_denominator(200).denominator for v in x[:5000]]
    err=[abs(float(Fraction(float(v)).limit_denominator(200))-v) for v in x[:5000]]
    rnd=np.random.RandomState(0).rand(5000).astype(np.float32)
    errr=[abs(float(Fraction(float(v)).limit_denominator(200))-v) for v in rnd]
    print(c,"n(0,1)",len(x),"nunique",len(np.unique(x)),"median denom",np.median(dens),"frac exact(<1e-6)",np.mean(np.array(err)<1e-6),"random baseline",np.mean(np.array(errr)<1e-6))
