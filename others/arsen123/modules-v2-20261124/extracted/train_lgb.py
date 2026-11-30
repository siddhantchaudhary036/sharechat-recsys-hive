"""MIT. Leaf-wise boosting with frozen train-only row-local features."""
import argparse,gc,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score,log_loss

def run(a):
    sch=json.loads(Path('cache/schema.json').read_text())
    names=[c for c in sch['blocks'][a.block] if c not in ['feature2','feature57','feature58','feature59']]
    ix=[sch['names'].index(c) for c in names]
    meta=pd.read_parquet('cache/train_meta.parquet');y=meta.watched.to_numpy()
    fit=(meta.feature1<a.cutoff).to_numpy();valid=~fit
    if a.end:valid&=(meta.feature1<a.end).to_numpy()
    x=np.load('cache/train.npy',mmap_mode='r')[:,ix].copy(order='C')
    if a.cutoff<sch['cutoff']:
        for c in sch['maps']:
            if c in names:
                j=names.index(c);u=np.unique(x[fit,j]);u=u[np.isfinite(u)]
                x[:,j]=pd.Series(x[:,j]).map({float(v):i for i,v in enumerate(u)}).to_numpy(np.float32)
    cats=[] if a.ordinal else [n for n in names if n in sch['maps']]
    params=dict(objective='binary',metric='auc',learning_rate=.025,num_leaves=a.leaves,
                max_bin=255,min_data_in_leaf=a.minleaf,feature_fraction=.7,bagging_fraction=.85,bagging_freq=1,
                lambda_l2=10,lambda_l1=.1,cat_smooth=30,verbosity=-1,num_threads=4,seed=101,
                deterministic=True,force_col_wise=True)
    start=time.time()
    if a.full:
        config=json.loads(Path(f'artifacts/{a.name}_validation.json').read_text())
        params=config['params'];d=lgb.Dataset(x,label=y,feature_name=names,categorical_feature=cats)
        model=lgb.train(params,d,num_boost_round=config['rounds']);del d,x;gc.collect()
        model.save_model(f'models/{a.name}_full.txt')
        test=np.load('cache/test.npy',mmap_mode='r')
        pred=np.concatenate([model.predict(test[s:s+32768,ix],num_threads=4) for s in range(0,len(test),32768)])
        np.testing.assert_allclose(model.predict(test[:100,ix][::-1],num_threads=4),pred[:100][::-1],rtol=1e-12)
        np.save(f'predictions/{a.name}_test.npy',pred)
        ids=pd.read_parquet('cache/test_meta.parquet').id
        pd.DataFrame({'id':ids,'watched':pred}).to_csv(f'predictions/{a.name}.csv',index=False)
        print('full complete',a.name,time.time()-start,flush=True)
    else:
        d=lgb.Dataset(x[fit],label=y[fit],feature_name=names,categorical_feature=cats)
        dv=lgb.Dataset(x[valid],label=y[valid],reference=d,feature_name=names,categorical_feature=cats)
        model=lgb.train(params,d,num_boost_round=a.rounds,valid_sets=[dv],callbacks=[lgb.early_stopping(120),lgb.log_evaluation(100)])
        pred=model.predict(x[valid],num_threads=4)
        half=(meta.feature1[valid]>=pd.Timestamp(a.cutoff)+pd.Timedelta(hours=12)).to_numpy()
        result=dict(auc=roc_auc_score(y[valid],pred),logloss=log_loss(y[valid],pred),half_auc=[roc_auc_score(y[valid][h],pred[h]) for h in [~half,half]],
                    rounds=model.best_iteration,params=params,names=names,cutoff=a.cutoff,end=a.end,seconds=time.time()-start)
        Path(f'artifacts/{a.name}_validation.json').write_text(json.dumps(result,indent=2))
        model.save_model(f'models/{a.name}_valid.txt');np.save(f'predictions/{a.name}_valid.npy',pred)
        print({k:v for k,v in result.items() if k!='names'},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--leaves',type=int,default=31)
    p.add_argument('--minleaf',type=int,default=300);p.add_argument('--block',default='rich');p.add_argument('--rounds',type=int,default=2000)
    p.add_argument('--cutoff',default='2026-10-27 18:00:00');p.add_argument('--end');p.add_argument('--full',action='store_true');p.add_argument('--ordinal',action='store_true');run(p.parse_args())
