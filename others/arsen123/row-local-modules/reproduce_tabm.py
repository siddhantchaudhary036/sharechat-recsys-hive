"""MIT. Reproduce the verified final solution; never uploads to Kaggle."""
import argparse,subprocess,sys
from pathlib import Path

TREE_RUNS=[
 ['train.py','--name','corrected_d5','--block','rich','--depth','5','--lr','.03','--rounds','1800','--nodate'],
 ['train.py','--name','corrected_d8','--block','rich','--depth','8','--lr','.025','--rounds','1500','--nodate','--colsample','.45'],
 ['cat_train.py','--name','corrected_cat','--block','rich','--depth','7','--lr','.04'],
]
NEURAL_RUNS=[
 ['tabm_train.py','--name','tabm_ple','--ple','--epochs','16'],
 ['tabm_train.py','--name','tabm_ple32','--ple','--k','32','--width','384','--dropout','.25','--wd','.03','--lr','.0007','--epochs','18'],
 ['tabm_train.py','--name','tabm_rawple','--block','raw','--ple','--no-activation','--embedding-dim','8','--k','16','--width','384','--dropout','.3','--wd','.03','--lr','.0007','--epochs','18','--seed','17'],
 ['tabm_train.py','--name','tabm_raw42','--block','raw','--ple','--no-activation','--embedding-dim','8','--k','16','--width','384','--dropout','.3','--wd','.03','--lr','.0007','--epochs','18','--seed','42'],
 ['tabm_train.py','--name','tabm_raw48','--block','raw','--ple','--bins','48','--no-activation','--embedding-dim','8','--k','16','--width','384','--dropout','.3','--wd','.05','--lr','.0005','--epochs','18','--seed','2026'],
]
def call(args):subprocess.run([sys.executable,'-W','ignore',*args],check=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--validate-only',action='store_true');a=p.parse_args()
    for d in ['artifacts','models','predictions']:Path(d).mkdir(exist_ok=True)
    call(['row_features.py','--data',a.data,'--out','cache'])
    for args in TREE_RUNS+NEURAL_RUNS:call(args)
    for args in NEURAL_RUNS:call(['verify_tabm.py',args[args.index('--name')+1],'valid'])
    if a.validate_only:return
    for args in TREE_RUNS+NEURAL_RUNS:call(args+['--full'])
    for args in NEURAL_RUNS:call(['verify_tabm.py',args[args.index('--name')+1],'full'])
    call(['final_blend.py']);call(['final_candidate.py'])
    print('Final artifact: predictions/final_candidate.csv. No automatic upload.')
if __name__=='__main__':main()
