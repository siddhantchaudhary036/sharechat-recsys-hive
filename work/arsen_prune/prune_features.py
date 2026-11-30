"""Drop-columns pass-through for Arsen's row_features.py (his file imported UNCHANGED).

Removes the 102 raw drift columns (timescreen screen.json blocks 255-286, 434-475, 504-531 of our 767-col matrix =
feature294-325, feature473-514, feature543-570) from his `numeric` list BEFORE his feature engineering, and drops the
35 engineered dot_a_b columns that make up our 8th drift block (588-622 = dot_26_44 .. dot_31_43) after it.
His latent_a_b (uses dot_a_b) and cos_a_b are kept, as in the verified 630-col XGB recipe (only the 137 are dropped).
Engineered features that change: missing_numeric (counts NaN over 482 instead of 584 raw numerics). No rate_/trend_/
age_/norm_ feature uses a dropped raw column.

  python prune_features.py --data <raw dir> --out cache [--drop none]
"""
import argparse, sys

DROP_RAW = [f'feature{i}' for i in list(range(294, 326)) + list(range(473, 515)) + list(range(543, 571))]
DROP_ENG = [f'dot_{a}_{b}' for a, b in
            [(26, 44), (26, 45), (26, 46)] + [(a, b) for a in range(27, 31) for b in range(40, 47)] + [(31, b) for b in range(40, 44)]]
assert len(DROP_RAW) == 102 and len(DROP_ENG) == 35

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--data', required=True); p.add_argument('--out', default='cache')
    p.add_argument('--drop', default='drift137', choices=['drift137', 'none']); a = p.parse_args()
    import row_features as rf
    if a.drop == 'drift137':
        orig = rf.transform
        raw, eng = set(DROP_RAW), set(DROP_ENG)

        def transform(t, numeric, maps):
            x, names, blocks = orig(t, [c for c in numeric if c not in raw], maps)
            keep = [i for i, n in enumerate(names) if n not in eng]
            assert len(names) - len(keep) == len(eng)
            return x[:, keep], [names[i] for i in keep], {k: [n for n in v if n not in eng] for k, v in blocks.items()}
        rf.transform = transform
    rf.build(a.data, a.out)
    print('prune_features done, drop =', a.drop, flush=True)
