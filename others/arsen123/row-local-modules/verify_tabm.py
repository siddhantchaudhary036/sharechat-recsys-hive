"""Replay saved validation/full models under FP32 and test pointwise invariance."""
import argparse,json,gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tabm import TabM
from rtdl_num_embeddings import PiecewiseLinearEmbeddings,PeriodicEmbeddings
from sklearn.metrics import roc_auc_score
from tabm_train import predict
from neural import prep

def run(name,split):
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    conf=json.loads(Path(f'artifacts/{name}_validation.json').read_text());a=conf['args']
    sch=json.loads(Path('cache/schema.json').read_text());names=conf['names'];ix=[sch['names'].index(n) for n in names]
    stats=dict(np.load(f'models/{name}_{split}_scaler.npz'));keep=stats['keep']
    data='train' if split=='valid' else 'test'
    raw=np.load(f'cache/{data}.npy',mmap_mode='r')[:,ix];X,C,_=prep(raw,conf['cidx'],stats=stats);X=X[:,keep].copy();del raw;gc.collect()
    bins=torch.load(f'models/{name}_{split}_bins.pt',weights_only=True)
    emb=PiecewiseLinearEmbeddings(bins,a.get('embedding_dim',8),activation=not a.get('no_activation',False),version='B') if bins is not None else None
    if a.get('periodic',False):emb=PeriodicEmbeddings(X.shape[1],a.get('embedding_dim',8),lite=True,frequency_init_scale=.02)
    model=TabM.make(n_num_features=X.shape[1],cat_cardinalities=conf['cards'],d_out=1,num_embeddings=emb,
                   k=a['k'],n_blocks=a.get('blocks',3),d_block=a['width'],dropout=a['dropout']).cuda()
    model.load_state_dict(torch.load(f'models/{name}_{split}.pt',weights_only=True))
    X=torch.tensor(X,device='cuda');C=torch.tensor(C,device='cuda')
    if split=='valid':
        m=pd.read_parquet('cache/train_meta.parquet');ids=np.flatnonzero((m.feature1>=a['cutoff']).to_numpy())
    else:ids=np.arange(len(X))
    pred=predict(model,X,C,ids);check=predict(model,X,C,ids[:101][::-1].copy())
    np.testing.assert_allclose(check,pred[:101][::-1],rtol=1e-5,atol=1e-7)
    saved=np.load(f'predictions/{name}_{"valid" if split=="valid" else "test"}.npy')
    info=dict(name=name,split=split,batch_invariance='passed',max_change=float(np.max(np.abs(pred-saved))))
    if split=='valid':
        info['auc_fp32']=roc_auc_score(m.watched.to_numpy()[ids],pred)
        np.save(f'predictions/{name}_valid_tf32.npy',saved)
        np.save(f'predictions/{name}_valid.npy',pred)
    else:np.testing.assert_allclose(pred,saved,rtol=1e-7,atol=1e-8)
    Path(f'artifacts/{name}_{split}_verification.json').write_text(json.dumps(info,indent=2));print(info)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('split',choices=['valid','full']);a=p.parse_args();run(a.name,a.split)
