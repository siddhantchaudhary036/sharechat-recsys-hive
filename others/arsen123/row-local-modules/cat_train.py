"""MIT. Complementary native-categorical CatBoost with pointwise inference."""
import argparse, gc, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier,Pool
from sklearn.metrics import roc_auc_score,log_loss

def run(a):
    sch=json.loads(Path('cache/schema.json').read_text());names=sch['blocks'][a.block]
    ix=[sch['names'].index(c) for c in names];cats=[c for c in names if c in sch['maps']]
    def frame(split):
        x=pd.DataFrame(np.load(f'cache/{split}.npy',mmap_mode='r')[:,ix],columns=names)
        for c in cats:x[c]=x[c].fillna(-1).astype(np.int32)
        return x
    meta=pd.read_parquet('cache/train_meta.parquet');y=meta.watched.to_numpy();v=(meta.feature1>=a.cutoff).to_numpy()
    if a.end:v&=(meta.feature1<a.end).to_numpy()
    fit=(meta.feature1<a.cutoff).to_numpy();X=frame('train')
    params=dict(iterations=2500,depth=a.depth,learning_rate=a.lr,loss_function='Logloss',eval_metric='AUC',
                task_type='GPU',devices='0',thread_count=4,random_seed=a.seed,l2_leaf_reg=20,
                border_count=128,boosting_type='Plain',bootstrap_type='Bernoulli',subsample=.8,
                one_hot_max_size=20,max_ctr_complexity=1,verbose=200,allow_writing_files=False)
    if a.full:
        info=json.loads(Path(f'artifacts/{a.name}_validation.json').read_text())
        params=info['params'];params['iterations']=info['rounds']
        model=CatBoostClassifier(**params);model.fit(Pool(X,y,cat_features=cats));del X;gc.collect()
        model.save_model(f'models/{a.name}_full.cbm');T=frame('test')
        pred=model.predict_proba(Pool(T,cat_features=cats))[:,1]
        check=model.predict_proba(Pool(T.iloc[:100].iloc[::-1],cat_features=cats))[:,1]
        np.testing.assert_allclose(check,pred[:100][::-1],rtol=1e-6)
        np.save(f'predictions/{a.name}_test.npy',pred)
    else:
        tic=time.time();model=CatBoostClassifier(**params)
        model.fit(Pool(X.loc[fit],y[fit],cat_features=cats),eval_set=Pool(X.loc[v],y[v],cat_features=cats),early_stopping_rounds=200)
        pred=model.predict_proba(Pool(X.loc[v],cat_features=cats))[:,1]
        info=dict(auc=roc_auc_score(y[v],pred),logloss=log_loss(y[v],pred),rounds=model.get_best_iteration()+1,params=params,
                  block=a.block,cutoff=a.cutoff,end=a.end,seconds=time.time()-tic)
        model.save_model(f'models/{a.name}_valid.cbm');np.save(f'predictions/{a.name}_valid.npy',pred)
        Path(f'artifacts/{a.name}_validation.json').write_text(json.dumps(info,indent=2));print(info,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='cat_rich');p.add_argument('--block',default='rich');p.add_argument('--depth',type=int,default=7)
    p.add_argument('--lr',type=float,default=.04);p.add_argument('--seed',type=int,default=2026);p.add_argument('--full',action='store_true')
    p.add_argument('--cutoff',default='2026-10-27 18:00:00');p.add_argument('--end');run(p.parse_args())
