import pyarrow.parquet as pq, numpy as np, pandas as pd, sys
from sklearn.metrics import roc_auc_score
pf=pq.ParquetFile(sys.argv[1])
cols=[f'feature{i}' for i in range(60,190)]
names=pf.schema_arrow.names
tgt=[c for c in names if c=='watched']
n=pf.metadata.num_row_groups
rgs=list(range(0,n,max(1,n//8)))[:8]
df=pd.concat([pf.read_row_group(r,columns=cols+tgt).to_pandas().sample(20000,random_state=0).astype("float32") for r in rgs]).reset_index(drop=True)
print('rows',len(df),'rowgroups',n)
y=df['watched'].values
def auc(x):
    x=np.asarray(x,dtype=np.float32)
    m=~np.isnan(x); 
    if m.sum()<1000 or np.nanstd(x)==0: return np.nan
    a=roc_auc_score(y[m],x[m]); return max(a,1-a)
desc=[]
for c in cols:
    x=df[c].astype('float64').values
    desc.append((c,np.isnan(x).mean().round(3),np.nanmin(x),np.nanmedian(x),np.nanmax(x),len(np.unique(x[~np.isnan(x)])),np.all((x[~np.isnan(x)]%1)==0),round(auc(x),4)))
print(pd.DataFrame(desc,columns=['c','null','min','med','max','nuniq','int','auc']).to_string())
blocks=[(60,range(61,73)),(73,range(74,86)),(86,range(87,99)),(99,range(100,106)),(154,range(155,168)),(167,range(168,181)),(180,range(181,189))]
for d,nums in blocks:
    D=df[f'feature{d}'].astype('float64').values
    for i in nums:
        N=df[f'feature{i}'].astype('float64').values
        r=N/(np.abs(D)+1)
        frac_le=np.nanmean(N<=D)
        print(f'f{i}/f{d}: N<=D {frac_le:.3f} rawN {auc(N):.4f} rawD {auc(D):.4f} ratio {auc(r):.4f}')
print('trend')
for i in range(60,73):
    A=df[f'feature{i}'].astype('float64').values;B=df[f'feature{i+13}'].astype('float64').values
    print(f'f{i}/f{i+13}: corr {pd.Series(A).corr(pd.Series(B)):.3f} raw {auc(A):.4f} {auc(B):.4f} ratio {auc(A/(np.abs(B)+1)):.4f}')
