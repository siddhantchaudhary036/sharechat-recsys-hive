# Ensemble / diversity report — 6 models

## Individual (OOF = all train rows, harness folds)

| tag | OOF AUC | tail-OOT AUC | CV (json) |
|---|---|---|---|
| lgb_f1_a | 0.82043 | 0.82316 | 0.8204820509045062 |
| lgb_f2_a | 0.82062 | 0.82304 | 0.8206006753750652 |
| lgb_f2_b | 0.81948 | 0.82201 | 0.8194801400756241 |
| lgb_f3_a | 0.80599 | 0.81170 | 0.8081115650074482 |
| lgb_f3_c | 0.80770 | 0.81212 | 0.8076945437216964 |
| lgb_f4_a | 0.80688 | 0.81184 | 0.8072216517121046 |

## Diversity (on OOF predictions)

Pairwise Pearson r / mean|Δp|:

| | lgb_f2_a | lgb_f1_a | lgb_f2_b | lgb_f3_c | lgb_f4_a | lgb_f3_a |
|---|---|---|---|---|---|---|
| lgb_f2_a | 1.000 / 0.000 | 0.983 / 0.006 | 0.983 / 0.006 | 0.879 / 0.097 | 0.873 / 0.087 | 0.871 / 0.074 |
| lgb_f1_a | 0.983 / 0.006 | 1.000 / 0.000 | 0.982 / 0.007 | 0.878 / 0.097 | 0.873 / 0.087 | 0.870 / 0.074 |
| lgb_f2_b | 0.983 / 0.006 | 0.982 / 0.007 | 1.000 / 0.000 | 0.875 / 0.098 | 0.873 / 0.087 | 0.869 / 0.074 |
| lgb_f3_c | 0.879 / 0.097 | 0.878 / 0.097 | 0.875 / 0.098 | 1.000 / 0.000 | 0.975 / 0.022 | 0.969 / 0.032 |
| lgb_f4_a | 0.873 / 0.087 | 0.873 / 0.087 | 0.873 / 0.087 | 0.975 / 0.022 | 1.000 / 0.000 | 0.976 / 0.022 |
| lgb_f3_a | 0.871 / 0.074 | 0.870 / 0.074 | 0.869 / 0.074 | 0.969 / 0.032 | 0.976 / 0.022 | 1.000 / 0.000 |

Mean per-row cross-model std (ensemble entropy): 0.0453; mean pairwise |Δp| overall: 0.0581

## Blends

- top-2 average ['lgb_f2_a', 'lgb_f1_a']: OOF AUC 0.82113
- top-3 average ['lgb_f2_a', 'lgb_f1_a', 'lgb_f2_b']: OOF AUC 0.82106
- top-4 average ['lgb_f2_a', 'lgb_f1_a', 'lgb_f2_b', 'lgb_f3_c']: OOF AUC 0.81891
- top-5 average ['lgb_f2_a', 'lgb_f1_a', 'lgb_f2_b', 'lgb_f3_c', 'lgb_f4_a']: OOF AUC 0.81704
- top-6 average ['lgb_f2_a', 'lgb_f1_a', 'lgb_f2_b', 'lgb_f3_c', 'lgb_f4_a', 'lgb_f3_a']: OOF AUC 0.81573
- ALL average: OOF AUC 0.81573

Leave-one-out (all-average minus model):
- without lgb_f1_a: Δ -0.00157 (negative = model helps the blend)
- without lgb_f2_a: Δ -0.00158 (negative = model helps the blend)
- without lgb_f2_b: Δ -0.00146 (negative = model helps the blend)
- without lgb_f3_a: Δ +0.00131 (negative = model helps the blend)
- without lgb_f3_c: Δ +0.00141 (negative = model helps the blend)
- without lgb_f4_a: Δ +0.00139 (negative = model helps the blend)
- greedy Caruana (with replacement): OOF AUC 0.82113, weights {'lgb_f1_a': 1, 'lgb_f2_a': 1}
- logistic stacking (block-CV honest): AUC 0.81495, coefs {'lgb_f1_a': np.float64(1.626), 'lgb_f2_a': np.float64(1.607), 'lgb_f2_b': np.float64(1.535), 'lgb_f3_a': np.float64(1.016), 'lgb_f3_c': np.float64(2.072), 'lgb_f4_a': np.float64(1.496)}

**Best: top2_avg (OOF 0.82113)** — saved blend_top2_avg_{oof,test}.npy; test mean=0.0489

Best single: lgb_f2_a OOF 0.82062
