"""MIT. Reproduce the November 24 nine-model row-independent ensemble; no automatic uploads.

Usage: python reproduce_v9.py --data /kaggle/input/competitions/sharechat [--validate-only]
"""
import argparse, subprocess, sys
from pathlib import Path

XGB = 'train.py'; TABM = 'tabm_experiment.py'; CAT = 'cat_train.py'
RICH_TABM = ['--block', 'rich', '--bins', '32', '--k', '32', '--width', '384', '--dropout', '.25',
             '--wd', '.03', '--lr', '.0007', '--epochs', '18']
RUNS = [
    [XGB, '--name', 'shallow4', '--block', 'rich', '--depth', '4', '--lr', '.025', '--rounds', '2600', '--nodate', '--seed', '73', '--colsample', '.65'],
    [XGB, '--name', 'finebins', '--block', 'rich', '--depth', '6', '--lr', '.025', '--rounds', '2200', '--nodate', '--seed', '73', '--colsample', '.5', '--maxbin', '1024'],
    [XGB, '--name', 'd5s7', '--block', 'rich', '--depth', '5', '--lr', '.03', '--rounds', '2600', '--nodate', '--seed', '7', '--colsample', '.5'],
    [XGB, '--name', 'd8raw', '--block', 'raw', '--depth', '8', '--lr', '.02', '--rounds', '3000', '--nodate', '--seed', '5', '--colsample', '.3', '--mcw', '50'],
    [CAT, '--name', 'cat73', '--block', 'rich', '--depth', '7', '--lr', '.04', '--seed', '73'],
    [TABM, '--name', 'rich73', *RICH_TABM, '--normalization', 'log', '--seed', '73'],
    [TABM, '--name', 'rich11', *RICH_TABM, '--normalization', 'quantile', '--seed', '11'],
    [TABM, '--name', 'raw73', '--block', 'raw', '--normalization', 'log', '--bins', '48', '--k', '16', '--width', '384',
     '--dropout', '.3', '--wd', '.03', '--lr', '.0007', '--epochs', '18', '--seed', '73'],
    [TABM, '--name', 'qraw23', '--block', 'raw', '--normalization', 'quantile', '--bins', '16', '--k', '32', '--width', '384',
     '--dropout', '.3', '--input-dropout', '.05', '--wd', '.03', '--lr', '.0007', '--epochs', '18', '--seed', '23'],
]

def main():
    p = argparse.ArgumentParser(); p.add_argument('--data', required=True); p.add_argument('--validate-only', action='store_true')
    a = p.parse_args(); root = Path(__file__).resolve().parent
    def call(args): subprocess.run([sys.executable, '-W', 'ignore', str(root / args[0]), *args[1:]], check=True)
    call(['row_features.py', '--data', a.data, '--out', 'cache'])
    for args in RUNS: call(args)                     # temporal validation + early stopping
    if not a.validate_only:
        for args in RUNS: call([*args, '--full'])    # refit on all labelled rows with the selected rounds/epochs
        call(['blend_v9.py'])

if __name__ == '__main__': main()
