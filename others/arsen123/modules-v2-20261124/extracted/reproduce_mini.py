"""MIT. Exact commands for the November 24 four-model experiment."""
import argparse,subprocess,sys
from pathlib import Path

def run():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--validate-only',action='store_true');a=p.parse_args()
    root=Path(__file__).resolve().parent
    def command(script,*args):
        source=root/script
        if not source.exists():source=root/'recovered/modules'/script
        subprocess.run([sys.executable,str(source),*args],check=True)
    command('row_features.py','--data',a.data,'--out','cache')
    commands=[('train.py',['--name','d3_101','--block','rich','--nodate','--depth','3','--lr','.025','--colsample','.8','--mcw','20','--seed','101','--rounds','3500']),
              ('train_lgb.py',['--name','lgb31ord','--leaves','31','--ordinal']),
              ('train_mini.py',[]),
              ('train_mini.py',['--name','miniraw101','--block','raw','--bins','16','--normalization','quantile','--k','16','--width','256'])]
    for script,args in commands:
        command(script,*args)
        if not a.validate_only:command(script,*args,'--full')
    top=['--name','minitop250','--top','250','--bins','32','--k','32','--width','256','--dropout','.25','--wd','.03']
    command('train_mini.py',*top)
    if not a.validate_only:
        command('train_mini.py',*top,'--full')
        command('blend_mini.py')
        command('blend_final.py')

if __name__=='__main__':run()
