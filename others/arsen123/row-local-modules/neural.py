"""MIT. Small regularized row-local Deep & Cross network; no entity histories."""
import argparse,json,gc,time,random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_auc_score

class Network(nn.Module):
    def __init__(self,n,cards):
        super().__init__()
        self.emb=nn.ModuleList([nn.Embedding(c,min(16,max(3,int(c**.25)*2))) for c in cards])
        size=n+sum(e.embedding_dim for e in self.emb)
        self.cross=nn.ModuleList([nn.Sequential(nn.Linear(size,32,bias=False),nn.Linear(32,size)) for _ in range(2)])
        self.deep=nn.Sequential(nn.Linear(size,256),nn.BatchNorm1d(256),nn.SiLU(),nn.Dropout(.4),
                                nn.Linear(256,128),nn.BatchNorm1d(128),nn.SiLU(),nn.Dropout(.4))
        self.out=nn.Linear(size+128,1);nn.init.constant_(self.out.bias,-3)
    def forward(self,x,c):
        x=torch.cat([x]+[e(c[:,i]) for i,e in enumerate(self.emb)],1);z=x
        for layer in self.cross:z=z+.1*x*layer(z)
        return self.out(torch.cat([z,self.deep(x)],1)).squeeze(1)

def prep(raw,cidx,fit=None,stats=None):
    C=np.nan_to_num(raw[:,cidx],nan=-1).astype(np.int64)+1
    X=np.delete(raw,cidx,axis=1)
    missing=np.isnan(X).astype(np.float32)
    X=np.sign(X)*np.log1p(np.abs(X))
    if stats is None:
        mean=np.nan_to_num(np.nanmean(X[fit],axis=0));std=np.maximum(.05,np.nan_to_num(np.nanstd(X[fit],axis=0)))
        stats=dict(mean=mean,std=std,missing=np.flatnonzero(missing[fit].mean(0)>.01))
    X=np.nan_to_num((X-stats['mean'])/stats['std'],nan=0,posinf=8,neginf=-8).clip(-8,8)
    return np.column_stack([X,missing[:,stats['missing']]]),C,stats

def predict(model,X,C,idx):
    # TF32 GEMM can change rounding with batch shape. Full FP32 at inference
    # makes row/batch comparisons tight without changing model semantics.
    model.eval();out=[];previous=torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.no_grad():
        for s in range(0,len(idx),8192):
            ix=idx[s:s+8192];out.append(model(X[ix],C[ix]).sigmoid().cpu().numpy())
    torch.backends.cuda.matmul.allow_tf32=previous
    return np.concatenate(out)

def run(a):
    torch.set_num_threads(4);torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    sch=json.loads(Path('cache/schema.json').read_text());names=sch['blocks']['rich'];idx=[sch['names'].index(c) for c in names]
    cats=[c for c in names if c in sch['maps']];cidx=[names.index(c) for c in cats]
    cards=[len(sch['maps'][c])+1 for c in cats]
    if a.infer:
        info=json.loads(Path(f'artifacts/{a.name}_validation.json').read_text())
        stats=dict(np.load(f'models/{a.name}_full_scaler.npz'))
        raw=np.load('cache/test.npy',mmap_mode='r')[:,idx];X,C,_=prep(raw,cidx,stats=stats)
        model=Network(X.shape[1],cards).cuda();model.load_state_dict(torch.load(f'models/{a.name}_full.pt',weights_only=True))
        X=torch.tensor(X,device='cuda');C=torch.tensor(C,device='cuda');pred=predict(model,X,C,np.arange(len(X)))
        check=predict(model,X,C,np.arange(99,-1,-1));np.testing.assert_allclose(check,pred[:100][::-1],rtol=1e-5,atol=1e-7)
        np.save(f'predictions/{a.name}_test.npy',pred);print('FP32 batch invariance passed',a.name,flush=True);return
    meta=pd.read_parquet('cache/train_meta.parquet');y=meta.watched.to_numpy(np.float32);v=(meta.feature1>=sch['cutoff']).to_numpy()
    fit=np.arange(len(y)) if a.full else np.flatnonzero(~v);valid=np.flatnonzero(v)
    raw=np.load('cache/train.npy',mmap_mode='r')[:,idx]
    X,C,stats=prep(raw,cidx,fit=fit);del raw;gc.collect()
    np.savez(f'models/{a.name}_{"full" if a.full else "valid"}_scaler.npz',**stats)
    X=torch.tensor(X,device='cuda');C=torch.tensor(C,device='cuda');Y=torch.tensor(y,device='cuda')
    model=Network(X.shape[1],cards).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.1)
    epochs=json.loads(Path(f'artifacts/{a.name}_validation.json').read_text())['epochs'] if a.full else 12
    best=0;history=[];best_epoch=0
    for epoch in range(1,epochs+1):
        model.train();order=np.random.permutation(fit);tic=time.time()
        for g in opt.param_groups:g['lr']=.0005*(.8**max(0,epoch-2))
        for s in range(0,len(order),2048):
            ix=order[s:s+2048]
            if len(ix)<2:continue
            opt.zero_grad(set_to_none=True);logit=model(X[ix],C[ix])
            loss=nn.functional.binary_cross_entropy_with_logits(logit,Y[ix]);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
        if not a.full:
            pred=predict(model,X,C,valid);auc=roc_auc_score(y[valid],pred)
            history.append(dict(epoch=epoch,auc=auc));print(epoch,auc,time.time()-tic,flush=True)
            if auc>best:
                best=auc;best_epoch=epoch;torch.save(model.state_dict(),f'models/{a.name}_valid.pt');np.save(f'predictions/{a.name}_valid.npy',pred)
            if epoch-best_epoch>=3:break
        else:print('full',epoch,flush=True)
    if not a.full:
        Path(f'artifacts/{a.name}_validation.json').write_text(json.dumps(dict(auc=best,epochs=best_epoch,history=history,seed=a.seed,cards=cards,input_dim=X.shape[1]),indent=2))
    else:
        torch.save(model.state_dict(),f'models/{a.name}_full.pt');del X,C,Y;gc.collect();torch.cuda.empty_cache()
        raw=np.load('cache/test.npy',mmap_mode='r')[:,idx];X,C,_=prep(raw,cidx,stats=stats)
        X=torch.tensor(X,device='cuda');C=torch.tensor(C,device='cuda');pred=predict(model,X,C,np.arange(len(X)))
        check=predict(model,X,C,np.arange(99,-1,-1));np.testing.assert_allclose(check,pred[:100][::-1],rtol=1e-4,atol=1e-6)
        np.save(f'predictions/{a.name}_test.npy',pred)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='nn_rich');p.add_argument('--seed',type=int,default=2026);p.add_argument('--full',action='store_true');p.add_argument('--infer',action='store_true');run(p.parse_args())
