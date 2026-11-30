"""MIT original training workflow. TabM is an attributed third-party dependency."""
import argparse, gc, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, log_loss
from tabm import TabM
from rtdl_num_embeddings import PiecewiseLinearEmbeddings, PeriodicEmbeddings, compute_bins
from neural import prep

def predict(model, x, c, ix):
    model.eval(); out=[]
    with torch.no_grad():
        for s in range(0,len(ix),2048):
            j=ix[s:s+2048]; out.append(model(x[j],c[j] if c is not None else None).sigmoid().mean(1).flatten().cpu().numpy())
    return np.concatenate(out)

def run(a):
    torch.set_num_threads(4); torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    sch=json.loads(Path('cache/schema.json').read_text())
    names=[n for n in sch['blocks'][a.block] if n not in ['feature2','feature57','feature58','feature59']]
    # Large hash category codes are not meaningful ordered scalars; omit them.
    names=[n for n in names if n not in sch['maps'] or len(sch['maps'][n])<=64]
    ci=[i for i,n in enumerate(names) if n in sch['maps']];cards=[len(sch['maps'][names[i]])+1 for i in ci]
    ix=[sch['names'].index(n) for n in names]
    meta=pd.read_parquet('cache/train_meta.parquet'); y=meta.watched.to_numpy(np.float32)
    vm=(meta.feature1>=a.cutoff).to_numpy()
    if a.end:vm&=(meta.feature1<a.end).to_numpy()
    valid=np.flatnonzero(vm);fit=np.flatnonzero((meta.feature1<a.cutoff).to_numpy())
    if a.full:fit=np.arange(len(y))
    raw=np.load('cache/train.npy',mmap_mode='r')[:,ix]
    if a.cutoff < sch['cutoff'] and not a.full:
        for j in ci:
            values=np.unique(raw[fit,j]);values=values[np.isfinite(values)]
            raw[:,j]=pd.Series(raw[:,j]).map({float(v):i for i,v in enumerate(values)}).to_numpy(np.float32)
    X,C,stats=prep(raw,ci,fit=fit);del raw;gc.collect()
    # Remove constant channels based only on fit rows (PLE requires >=2 values).
    keep=np.std(X[fit[:min(len(fit),100000)]],axis=0)>1e-7
    X=X[:,keep].copy();stats['keep']=keep
    np.savez(f'models/{a.name}_{"full" if a.full else "valid"}_scaler.npz',**stats)
    bins=None
    if a.ple:
        sample=np.random.choice(fit,min(len(fit),100000),replace=False)
        extra=dict(y=torch.tensor(y[sample]),regression=False,tree_kwargs={'min_samples_leaf':500,'random_state':a.seed}) if a.tree_bins else {}
        bins=compute_bins(torch.tensor(X[sample]),n_bins=a.bins,**extra)
    config=dict(names=names,cidx=ci,cards=cards,n_num_features=X.shape[1],k=a.k,width=a.width,ple=a.ple,dropout=a.dropout)
    torch.save(bins,f'models/{a.name}_{"full" if a.full else "valid"}_bins.pt')
    emb=PiecewiseLinearEmbeddings(bins,a.embedding_dim,activation=not a.no_activation,version='B') if bins is not None else None
    if a.periodic:emb=PeriodicEmbeddings(X.shape[1],a.embedding_dim,lite=True,frequency_init_scale=.02)
    model=TabM.make(n_num_features=X.shape[1],cat_cardinalities=cards,d_out=1,num_embeddings=emb,
                    k=a.k,n_blocks=a.blocks,d_block=a.width,dropout=a.dropout).cuda()
    X=torch.tensor(X,device='cuda');C=torch.tensor(C,device='cuda');Y=torch.tensor(y,device='cuda')
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.wd)
    epochs=json.loads(Path(f'artifacts/{a.name}_validation.json').read_text())['epochs'] if a.full else (a.fixed_epochs or a.epochs)
    best=0;best_epoch=0;history=[]
    for epoch in range(1,epochs+1):
        tic=time.time();model.train();order=np.random.permutation(fit)
        for group in opt.param_groups:group['lr']=a.lr*(.8**max(0,epoch-3))
        for s in range(0,len(order),1024):
            j=order[s:s+1024];opt.zero_grad(set_to_none=True)
            pred=model(X[j],C[j]).squeeze(-1)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(pred,Y[j,None].expand_as(pred),pos_weight=torch.tensor(a.posweight,device='cuda'))
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
        if a.full:
            print('full',epoch,time.time()-tic,flush=True);continue
        p=predict(model,X,C,valid);auc=roc_auc_score(y[valid],p)
        history.append(dict(epoch=epoch,auc=auc,seconds=time.time()-tic));print(history[-1],flush=True)
        if auc>best or a.fixed_epochs:
            best=auc;best_epoch=epoch
            torch.save(model.state_dict(),f'models/{a.name}_valid.pt');np.save(f'predictions/{a.name}_valid.npy',p)
        if epoch-best_epoch>=3 and not a.fixed_epochs:break
    if not a.full:
        config.update(auc=best,epochs=best_epoch,history=history,args=vars(a))
        Path(f'artifacts/{a.name}_validation.json').write_text(json.dumps(config,indent=2))
    else:
        torch.save(model.state_dict(),f'models/{a.name}_full.pt')
        del X,C,Y;gc.collect();torch.cuda.empty_cache()
        raw=np.load('cache/test.npy',mmap_mode='r')[:,ix];X,C,_=prep(raw,ci,stats=stats);X=X[:,keep].copy();del raw
        X=torch.tensor(X,device='cuda');C=torch.tensor(C,device='cuda')
        torch.backends.cuda.matmul.allow_tf32=False
        p=predict(model,X,C,np.arange(len(X)))
        q=predict(model,X,C,np.arange(99,-1,-1))
        np.testing.assert_allclose(q,p[:100][::-1],rtol=1e-5,atol=1e-7)
        np.save(f'predictions/{a.name}_test.npy',p);print('full inference: row/order invariance passed',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='tabm1');p.add_argument('--block',default='rich')
    p.add_argument('--cutoff',default='2026-10-27 18:00:00');p.add_argument('--k',type=int,default=16)
    p.add_argument('--width',type=int,default=256);p.add_argument('--dropout',type=float,default=.15)
    p.add_argument('--lr',type=float,default=.001);p.add_argument('--wd',type=float,default=.01)
    p.add_argument('--seed',type=int,default=2026);p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--end');p.add_argument('--fixed-epochs',type=int)
    p.add_argument('--blocks',type=int,default=3);p.add_argument('--posweight',type=float,default=1)
    p.add_argument('--bins',type=int,default=16);p.add_argument('--embedding-dim',type=int,default=8)
    p.add_argument('--tree-bins',action='store_true');p.add_argument('--no-activation',action='store_true');p.add_argument('--periodic',action='store_true')
    p.add_argument('--ple',action='store_true');p.add_argument('--full',action='store_true');run(p.parse_args())
