# tabr2 test preds ready (merge session ask, 02:47)

- out/merge/test/tabr2.csv: id,watched, 1,037,090 rows, ids == sample_submission order, values finite in [0,1],
  mean 0.0492, sha256[:12] d0a11adae6aa. = sigmoid(mean logit) of 2 seeds of the FULL fit (all train rows, bank =
  train rows only, float64 neighbour search; row-order diff 1e-6 / 6e-8). Seed corr on test 0.990.
- V2 fold preds: out/tabr/screen/A3/V2/s{0,1}_ep5_va.npy (2-seed bag 0.83932). Leg `tabr2` in work/merge/legs.json.
- Registry: out/registry/tabr2/{v2,full}/ + MANIFEST.md (preds, ep5 weights, prep stats).
- Reminder: V2-half check base4+tabr2 = base4 (weight 0).
- GPU: bruno now runs the reopened tabr idea screens (V2, 2 seeds each, ~2 h), launched only when all profiles are idle.
