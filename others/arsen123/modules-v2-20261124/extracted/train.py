"""MIT. Temporal validation and exact-round full refit of row-local XGBoost."""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score,log_loss

def run(a):
    for d in ['models','artifacts','predictions']:Path(d).mkdir(exist_ok=True)
    sch=json.loads(Path(a.cache,'schema.json').read_text())
    selected=sch['blocks'][a.block]
    if a.nodate:selected=[c for c in selected if c not in ['feature57','feature58','feature59']]
    ix=[sch['names'].index(c) for c in selected]
    meta=pd.read_parquet(Path(a.cache,'train_meta.parquet'))
    y=meta.watched.to_numpy();t=meta.feature1
    valid=(t>=a.cutoff).to_numpy()
    if a.end:valid &= (t<a.end).to_numpy()
    fit=(t<a.cutoff).to_numpy()
    params=dict(objective='binary:logistic',eval_metric='auc',tree_method='hist',device=a.device,
                learning_rate=a.lr,max_depth=a.depth,subsample=.85,colsample_bytree=.7,
                min_child_weight=a.mcw,reg_lambda=a.l2,max_bin=a.maxbin,seed=a.seed,nthread=4,
                scale_pos_weight=a.posweight)
    params['colsample_bytree']=a.colsample
    if a.full:
        config=json.loads(Path(f'artifacts/{a.name}_validation.json').read_text())
        assert config['block']==a.block
        params=config['params'];params['device']=a.device
        rounds=config['rounds']
        X=np.load(Path(a.cache,'train.npy'),mmap_mode='r')[:,ix].copy(order='C')
        d=xgb.QuantileDMatrix(X,y,feature_names=selected,nthread=4,max_bin=params['max_bin'])
        del X;gc.collect();model=xgb.train(params,d,rounds);del d;gc.collect()
        model.save_model(f'models/{a.name}_full.ubj')
        test=np.load(Path(a.cache,'test.npy'),mmap_mode='r')
        preds=[]
        for start in range(0,len(test),32768):
            x=test[start:start+32768,ix].copy(order='C')
            preds.append(model.inplace_predict(x))
        pred=np.concatenate(preds)
        check=model.inplace_predict(test[:100,ix][::-1].copy(order='C'))
        np.testing.assert_allclose(check,pred[:100][::-1],rtol=1e-6)
        ids=pd.read_parquet(Path(a.cache,'test_meta.parquet')).id.to_numpy()
        assert len(pred)==len(ids) and len(np.unique(ids))==len(ids)
        assert np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
        np.save(f'predictions/{a.name}_test.npy',pred)
        path=Path(f'predictions/{a.name}.csv')
        pd.DataFrame({'id':ids,'watched':pred}).to_csv(path,index=False)
        info=dict(file=str(path),rows=len(pred),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),batch_invariance='passed',rounds=rounds)
        Path(f'artifacts/{a.name}_submission.json').write_text(json.dumps(info,indent=2))
        print(info,flush=True)
    else:
        X=np.load(Path(a.cache,'train.npy'),mmap_mode='r')[:,ix].copy(order='C')
        # For an earlier diagnostic split, rebuild categorical codes on its fit
        # period; future-only vocabulary entries become missing.
        if a.cutoff < sch['cutoff']:
            for c in sch['maps']:
                if c in selected:
                    j=selected.index(c);u=np.unique(X[fit,j]);u=u[np.isfinite(u)]
                    mapping={float(v):i for i,v in enumerate(u)}
                    X[:,j]=pd.Series(X[:,j]).map(mapping).to_numpy(np.float32)
        d=xgb.QuantileDMatrix(X[fit],y[fit],feature_names=selected,nthread=4,max_bin=a.maxbin)
        dv=xgb.QuantileDMatrix(X[valid],y[valid],ref=d,feature_names=selected,nthread=4,max_bin=a.maxbin)
        del X;gc.collect();start=time.time()
        model=xgb.train(params,d,a.rounds,evals=[(dv,'valid')],early_stopping_rounds=150,verbose_eval=100)
        model=model[:model.best_iteration+1];pr=model.predict(dv)
        metrics=dict(auc=roc_auc_score(y[valid],pr),logloss=log_loss(y[valid],pr),rounds=model.num_boosted_rounds(),params=params,
                     train_rows=int(fit.sum()),valid_rows=int(valid.sum()),block=a.block,cutoff=a.cutoff,end=a.end,
                     features=len(selected),seconds=time.time()-start,nodate=a.nodate)
        midpoint=t[valid].min()+(t[valid].max()-t[valid].min())/2
        half=(t[valid]>=midpoint).to_numpy()
        metrics['half_auc']=[roc_auc_score(y[valid][h],pr[h]) for h in [~half,half]]
        model.save_model(f'models/{a.name}_valid.ubj');np.save(f'predictions/{a.name}_valid.npy',pr)
        Path(f'artifacts/{a.name}_validation.json').write_text(json.dumps(metrics,indent=2))
        pd.Series(model.get_score(importance_type='gain')).sort_values(ascending=False).to_csv(f'artifacts/{a.name}_importance.csv')
        print(json.dumps(metrics,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',default='cache');p.add_argument('--name',required=True)
    p.add_argument('--block',choices=['base','latent','rich','raw'],default='base');p.add_argument('--full',action='store_true')
    p.add_argument('--cutoff',default='2026-10-27 18:00:00');p.add_argument('--end');p.add_argument('--nodate',action='store_true')
    p.add_argument('--depth',type=int,default=6);p.add_argument('--lr',type=float,default=.03);p.add_argument('--mcw',type=float,default=20)
    p.add_argument('--rounds',type=int,default=2000);p.add_argument('--seed',type=int,default=2026);p.add_argument('--device',default='cuda')
    p.add_argument('--posweight',type=float,default=1);p.add_argument('--colsample',type=float,default=.7)
    p.add_argument('--maxbin',type=int,default=256);p.add_argument('--l2',type=float,default=10)
    run(p.parse_args())
