"""MIT. Train-only quantile transforms and pointwise TabM ensembles.

TabM and numeric embeddings are installed Apache-2.0 dependencies. This workflow
extends our prior public trainer with quantile preprocessing and ranking loss.
"""
import argparse, gc, json, random, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import roc_auc_score, log_loss
from tabm import TabM
from rtdl_num_embeddings import PiecewiseLinearEmbeddings, compute_bins

def preprocess(raw, ci, fit=None, stats=None, normalization='quantile'):
    cats=np.nan_to_num(raw[:,ci],nan=-1).astype(np.int64)+1
    x=np.delete(raw,ci,axis=1).astype(np.float32)
    missing=~np.isfinite(x)
    if stats is None:
        sample=fit[np.linspace(0,len(fit)-1,min(100000,len(fit))).astype(int)]
        median=np.nan_to_num(np.nanmedian(x[sample],axis=0))
        keep=np.nan_to_num(np.nanstd(x[sample],axis=0))>1e-7
        mi=np.flatnonzero(missing[sample].mean(0)>.01)
        stats=dict(median=median,keep=keep,missing=mi,normalization=normalization)
    x=np.where(missing,stats['median'],x)[:,stats['keep']]
    if stats['normalization']=='quantile':
        if 'transformer' not in stats:
            # No validation/test rows enter the empirical CDF.
            tr=QuantileTransformer(n_quantiles=256,output_distribution='normal',subsample=100000,random_state=23)
            tr.fit(x[fit]);stats['transformer']=tr
        x=stats['transformer'].transform(x).astype(np.float32)
    else:
        x=np.sign(x)*np.log1p(np.abs(x))
        if 'mean' not in stats:
            stats['mean']=x[fit].mean(0);stats['std']=np.maximum(x[fit].std(0),.05)
        x=((x-stats['mean'])/stats['std']).clip(-8,8)
    x=np.column_stack([x,missing[:,stats['missing']]]).astype(np.float32)
    return x,cats,stats

def predict(model,x,c,idx):
    model.eval();out=[]
    previous=torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.no_grad():
        for start in range(0,len(idx),2048):
            j=idx[start:start+2048]
            out.append(model(x[j],c[j]).sigmoid().mean(1).flatten().cpu().numpy())
    torch.backends.cuda.matmul.allow_tf32=previous
    return np.concatenate(out)

def make_model(config,bins):
    a=config['args']
    emb=PiecewiseLinearEmbeddings(bins,a['embedding_dim'],activation=False,version='B') if bins is not None else None
    return TabM.make(n_num_features=config['n_num_features'],cat_cardinalities=config['cards'],d_out=1,
                     num_embeddings=emb,k=a['k'],n_blocks=a['blocks'],d_block=a['width'],dropout=a['dropout']).cuda()

def run(a):
    for folder in ['models','artifacts','predictions']:Path(folder).mkdir(exist_ok=True)
    torch.set_num_threads(4);torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    sch=json.loads(Path('cache/schema.json').read_text())
    names=[n for n in sch['blocks'][a.block] if n not in ['feature2','feature57','feature58','feature59']]
    names=[n for n in names if n not in sch['maps'] or len(sch['maps'][n])<=64]
    # nn_mini (Siddhant 23:10): repeat a numeric column so it appears N times in total (own PLE embedding per copy).
    if getattr(a,'repeat_col',None) and a.repeat_col in names:names+= [a.repeat_col]*(a.repeat_n-1)
    ci=[i for i,n in enumerate(names) if n in sch['maps']]
    cards=[len(sch['maps'][names[i]])+1 for i in ci]
    columns=[sch['names'].index(n) for n in names]
    meta=pd.read_parquet('cache/train_meta.parquet');y=meta.watched.to_numpy(np.float32)
    fit=np.flatnonzero((meta.feature1<a.cutoff).to_numpy())
    mask=(meta.feature1>=a.cutoff).to_numpy()
    if a.end:mask&=(meta.feature1<a.end).to_numpy()
    valid=np.flatnonzero(mask)
    phase='full' if a.full else 'valid';prefix=f'models/{a.name}_{phase}'
    if a.full:fit=np.arange(len(y))
    raw=np.load('cache/train.npy',mmap_mode='r')[:,columns]
    # The earlier diagnostic must not know categories first seen after its cutoff.
    cat_remap={}
    if a.cutoff<sch['cutoff'] and not a.full:
        for j in ci:
            vals=np.unique(raw[fit,j]);vals=vals[np.isfinite(vals)]
            cat_remap[j]={float(v):k for k,v in enumerate(vals)}
            raw[:,j]=pd.Series(raw[:,j]).map(cat_remap[j]).to_numpy(np.float32)
    x,c,stats=preprocess(raw,ci,fit=fit,normalization=a.normalization)
    del raw;gc.collect()
    stats['cat_remap']=cat_remap;joblib.dump(stats,prefix+'_preprocess.joblib')
    bins=None
    if a.bins:
        sample=np.random.choice(fit,min(len(fit),100000),replace=False)
        if getattr(a,'tree_mid',0):   # nn_mini 23:32: target-aware PLE bins (PLE-T), fitted on fit rows only
            sample=np.sort(np.random.choice(fit,min(len(fit),300000),replace=False))
            bins=compute_bins(torch.tensor(x[sample]),n_bins=a.bins,tree_kwargs=dict(min_samples_leaf=64,min_impurity_decrease=a.tree_mid),
                              y=torch.tensor(y[sample]),regression=False)
            print('tree bins: edges per feature min/median/max',min(len(t) for t in bins),int(np.median([len(t) for t in bins])),max(len(t) for t in bins),flush=True)
        else:bins=compute_bins(torch.tensor(x[sample]),n_bins=a.bins)
    torch.save(bins,prefix+'_bins.pt')
    config=dict(args=vars(a),names=names,columns=columns,cidx=ci,cards=cards,n_num_features=x.shape[1])
    model=make_model(config,bins);x=torch.tensor(x,device='cuda');c=torch.tensor(c,device='cuda');Y=torch.tensor(y,device='cuda')
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.wd)
    epochs=json.loads(Path(f'artifacts/{a.name}_validation.json').read_text())['epochs'] if a.full else a.epochs
    best=0.;best_epoch=0;history=[]
    for epoch in range(1,epochs+1):
        start=time.time();model.train();order=np.random.permutation(fit)
        for g in optimizer.param_groups:g['lr']=a.lr*.8**max(0,epoch-3)
        for s in range(0,len(order),a.batch):
            j=order[s:s+a.batch];optimizer.zero_grad(set_to_none=True)
            xx=x[j]
            if a.input_dropout:xx=torch.nn.functional.dropout(xx,a.input_dropout,True)
            logits=model(xx,c[j]).squeeze(-1)
            bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,Y[j,None].expand_as(logits))
            loss=bce
            if a.rank_weight:
                pos=logits[Y[j]>0];neg=logits[Y[j]==0]
                if len(pos) and len(neg):
                    ip=torch.randint(len(pos),(2048,),device='cuda');ineg=torch.randint(len(neg),(2048,),device='cuda')
                    ranking=torch.nn.functional.softplus(neg[ineg]-pos[ip]).mean()
                    loss=bce+a.rank_weight*ranking
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
        if a.full:
            print('full',epoch,round(time.time()-start,2),flush=True);continue
        pred=predict(model,x,c,valid);auc=roc_auc_score(y[valid],pred)
        history.append(dict(epoch=epoch,auc=auc,seconds=time.time()-start));print(history[-1],flush=True)
        if auc>best:
            best=auc;best_epoch=epoch;torch.save(model.state_dict(),prefix+'.pt');np.save(f'predictions/{a.name}_valid.npy',pred)
        if epoch-best_epoch>=4:break
    # nn_mini lever 4 (recency): 1 extra epoch on the last H hours of the fit window at lr/10, from the best
    # (V2) or final (full) weights. Base and fine-tuned predictions are both saved, so one run reads both.
    rec_state=None;base_state=None
    if getattr(a,'recency_hours',0):
        import copy
        if not a.full:model.load_state_dict(torch.load(prefix+'.pt',weights_only=True))
        base_state=copy.deepcopy(model.state_dict())
        ft=meta.feature1.iloc[fit];tmax=pd.Timestamp(a.cutoff) if not a.full else ft.max()
        rec=fit[(ft>=tmax-pd.Timedelta(hours=a.recency_hours)).to_numpy()]
        last=best_epoch if not a.full else epochs
        lr_ft=a.lr*.8**max(0,last-3)*a.recency_lr_mult
        opt2=torch.optim.AdamW(model.parameters(),lr=lr_ft,weight_decay=a.wd);model.train();order=np.random.permutation(rec)
        for s in range(0,len(order),a.batch):
            j=order[s:s+a.batch];opt2.zero_grad(set_to_none=True)
            logits=model(x[j],c[j]).squeeze(-1)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,Y[j,None].expand_as(logits))
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt2.step()
        rec_state=copy.deepcopy(model.state_dict());torch.save(rec_state,prefix+'_rec.pt')
        print('recency rows',len(rec),'lr',lr_ft,flush=True)
        if not a.full:
            pred=predict(model,x,c,valid);rec_auc=roc_auc_score(y[valid],pred);np.save(f'predictions/{a.name}_rec_valid.npy',pred)
            print('REC',rec_auc,flush=True)
        model.load_state_dict(base_state)
    if not a.full:
        if rec_state is not None:config['rec_auc']=rec_auc;config['rec_rows']=int(len(rec));config['rec_lr']=lr_ft
        config.update(auc=best,epochs=best_epoch,history=history)
        pred=np.load(f'predictions/{a.name}_valid.npy');config['logloss']=log_loss(y[valid],pred)
        half=(meta.feature1.iloc[valid]>=pd.Timestamp(a.cutoff)+pd.Timedelta(hours=12)).to_numpy()
        config['half_auc']=[roc_auc_score(y[valid][z],pred[z]) for z in [~half,half]]
        Path(f'artifacts/{a.name}_validation.json').write_text(json.dumps(config,indent=2));print('BEST',best,best_epoch,flush=True)
    else:
        torch.save(model.state_dict(),prefix+'.pt')
        Path(prefix+'_config.json').write_text(json.dumps(config,indent=2))
        del x,c,Y;gc.collect();torch.cuda.empty_cache()
        raw=np.load('cache/test.npy',mmap_mode='r')[:,columns]
        x,c,_=preprocess(raw,ci,stats=stats);del raw;gc.collect()
        x=torch.tensor(x,device='cuda');c=torch.tensor(c,device='cuda')
        pred=predict(model,x,c,np.arange(len(x)))
        check=predict(model,x,c,np.arange(99,-1,-1))
        single=predict(model,x,c,np.array([17]))
        np.testing.assert_allclose(check,pred[:100][::-1],atol=2e-7,rtol=1e-5)
        np.testing.assert_allclose(single,pred[17:18],atol=2e-7,rtol=1e-5)
        np.save(f'predictions/{a.name}_test.npy',pred)
        # Independent reconstruction from persisted weights and preprocessing.
        reload=make_model(config,torch.load(prefix+'_bins.pt',weights_only=False))
        reload.load_state_dict(torch.load(prefix+'.pt',weights_only=True))
        replay=predict(reload,x,c,np.arange(100))
        np.testing.assert_allclose(replay,check[::-1],atol=2e-7,rtol=1e-5)
        if rec_state is not None:
            model.load_state_dict(rec_state);np.save(f'predictions/{a.name}_rec_test.npy',predict(model,x,c,np.arange(len(x))))
        Path(f'artifacts/{a.name}_verification.json').write_text(json.dumps(dict(row_invariance=True,reload_exact=True,rows=len(pred))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--block',default='raw')
    p.add_argument('--normalization',choices=['quantile','log'],default='quantile')
    p.add_argument('--cutoff',default='2026-10-27 18:00:00');p.add_argument('--end');p.add_argument('--full',action='store_true')
    p.add_argument('--seed',type=int,default=23);p.add_argument('--bins',type=int,default=16);p.add_argument('--embedding-dim',type=int,default=8)
    p.add_argument('--k',type=int,default=16);p.add_argument('--blocks',type=int,default=3);p.add_argument('--width',type=int,default=256)
    p.add_argument('--dropout',type=float,default=.15);p.add_argument('--input-dropout',type=float,default=0)
    p.add_argument('--lr',type=float,default=.001);p.add_argument('--wd',type=float,default=.01)
    p.add_argument('--rank-weight',type=float,default=0);p.add_argument('--epochs',type=int,default=15);p.add_argument('--batch',type=int,default=1024)
    run(p.parse_args())
