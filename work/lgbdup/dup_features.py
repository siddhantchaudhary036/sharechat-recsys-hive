"""Copy-column pass-through for Arsen's row_features.py (his file imported UNCHANGED).

LightGBM has no per-feature sampling weight; feature_fraction .7 samples columns uniformly per tree. Appending exact
copies of feature54 raises its per-tree presence (1 col 70%, 2 cols 91%, 3 cols 97%) = manual feature_weights (N2 fw54).
Copies go at the END of every block that holds feature54, so all other columns keep their order.

  python dup_features.py --data <raw dir> --out cache --copies {0,1,2}
"""
import argparse
import numpy as np

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--data', required=True); p.add_argument('--out', default='cache')
    p.add_argument('--copies', type=int, default=0); a = p.parse_args()
    import row_features as rf
    if a.copies:
        orig = rf.transform

        def transform(t, numeric, maps):
            x, names, blocks = orig(t, numeric, maps)
            j = names.index('feature54'); extra = [f'feature54_c{k + 1}' for k in range(a.copies)]
            x = np.concatenate([x] + [x[:, j:j + 1]] * a.copies, axis=1)
            return x, names + extra, {k: (v + extra if 'feature54' in v else v) for k, v in blocks.items()}
        rf.transform = transform
    rf.build(a.data, a.out)
    print('dup_features done, copies =', a.copies, flush=True)
