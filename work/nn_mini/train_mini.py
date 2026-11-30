"""MIT. A more strongly shared TabM-mini backbone for the same row-local inputs."""
import argparse
import sys
import json
from pathlib import Path
if not (Path(__file__).resolve().parent/'tabm_experiment.py').exists():
    sys.path.insert(0,str(Path(__file__).resolve().parent/'recovered/modules'))
import tabm_experiment as training
from tabm import TabM
from rtdl_num_embeddings import PiecewiseLinearEmbeddings

def make_model(config,bins):
    a=config['args']
    emb=PiecewiseLinearEmbeddings(bins,a['embedding_dim'],activation=False,version='B') if bins is not None else None
    return TabM.make(n_num_features=config['n_num_features'],cat_cardinalities=config['cards'],d_out=1,
                     num_embeddings=emb,k=a['k'],n_blocks=a['blocks'],d_block=a['width'],dropout=a['dropout'],arch_type='tabm-mini').cuda()

training.make_model=make_model

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='mini101');p.add_argument('--block',default='rich')
    p.add_argument('--normalization',default='log');p.add_argument('--cutoff',default='2026-10-27 18:00:00');p.add_argument('--end');p.add_argument('--full',action='store_true')
    p.add_argument('--seed',type=int,default=101);p.add_argument('--bins',type=int,default=32);p.add_argument('--embedding-dim',type=int,default=8)
    p.add_argument('--k',type=int,default=32);p.add_argument('--blocks',type=int,default=3);p.add_argument('--width',type=int,default=384)
    p.add_argument('--dropout',type=float,default=.2);p.add_argument('--input-dropout',type=float,default=0)
    p.add_argument('--lr',type=float,default=.001);p.add_argument('--wd',type=float,default=.01)
    p.add_argument('--rank-weight',type=float,default=0);p.add_argument('--epochs',type=int,default=15);p.add_argument('--batch',type=int,default=1024)
    p.add_argument('--top',type=int,default=0)
    p.add_argument('--recency-hours',type=float,default=0);p.add_argument('--recency-lr-mult',type=float,default=.1)
    p.add_argument('--repeat-col');p.add_argument('--repeat-n',type=int,default=1)
    p.add_argument('--tree-mid',type=float,default=0)
    a=p.parse_args()
    if a.top:
        import xgboost as xgb
        schema_path=Path('cache/schema.json');schema=json.loads(schema_path.read_text())
        model=xgb.Booster();model.load_model('models/d3_101_valid.ubj')
        gain=model.get_score(importance_type='gain')
        # Selection uses the fit-period tree's gains, not correlations with held-out labels.
        selected=sorted(gain,key=gain.get,reverse=True)[:a.top]
        schema['blocks'][f'top{a.top}']=[n for n in schema['blocks']['rich'] if n in selected or (n in schema['maps'] and len(schema['maps'][n])<=64)]
        schema_path.write_text(json.dumps(schema,indent=2));a.block=f'top{a.top}'
    training.run(a)
