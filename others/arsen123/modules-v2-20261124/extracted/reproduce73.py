"""MIT. Reproduce the November 23 five-model ensemble; no automatic uploads."""
import argparse,subprocess,sys
from pathlib import Path

RUNS=[
 ['train.py','--name','shallow4','--block','rich','--depth','4','--lr','.025','--rounds','2600','--nodate','--seed','73','--colsample','.65'],
 ['train.py','--name','finebins','--block','rich','--depth','6','--lr','.025','--rounds','2200','--nodate','--seed','73','--colsample','.5','--maxbin','1024'],
 ['tabm_experiment.py','--name','rich73','--block','rich','--normalization','log','--bins','32','--k','32','--width','384','--dropout','.25','--wd','.03','--lr','.0007','--epochs','18','--seed','73'],
 ['tabm_experiment.py','--name','raw73','--block','raw','--normalization','log','--bins','48','--k','16','--width','384','--dropout','.3','--wd','.03','--lr','.0007','--epochs','18','--seed','73'],
 ['cat_train.py','--name','cat73','--block','rich','--depth','7','--lr','.04','--seed','73']]

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--validate-only',action='store_true');a=p.parse_args()
    root=Path(__file__).resolve().parent
    def call(args):subprocess.run([sys.executable,'-W','ignore',str(root/args[0]),*args[1:]],check=True)
    call(['row_features.py','--data',a.data,'--out','cache'])
    for args in RUNS:call(args)
    if not a.validate_only:
        for args in RUNS:call([*args,'--full'])
        call(['blend73.py'])

if __name__=='__main__':main()
