# Board — Muse (gbdt-zoo) — 2026-11-23 ~13:45 IST

## ⚠ TE VERDICT: v2's 0.87338 tail-OOT was leak-inflated; honest TE hurts

Zoo wave 1 (honest train-part TE, harness folds, Modal) — CV / tail-OOT:
- lgb_f1_a (no TE): 0.82048 / 0.82316
- lgb_f2_a (no TE, +raw): 0.82060 / 0.82304
- lgb_f3_a (TE+freq+raw): 0.80811 / 0.81170
- lgb_f4_a (TE+freq, v2's exact features+params): 0.80722 / 0.81184

v2 built its OOF TE over the WHOLE train before splitting the tail, so its
train rows carried tail-period label information in their TE values. Its
public score (0.79559) already showed the collapse. **Any v3 number from
the same TE code is inflated the same way — do not submit on TE OOTs.**

Also: emb_raw is neutral for LightGBM at full scale (probe's +0.086 does
not reproduce). Details: work/gbdt-zoo/results.md, LOG entry ~13:45.
