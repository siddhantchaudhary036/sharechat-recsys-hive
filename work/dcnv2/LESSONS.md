# DCN-v2 path — LESSONS (final, at it20 completion, 2026-11-24)

Path: DCN-v2 (low-rank cross network + parallel deep tower) over the ShareChat
sandbox view, CPU-only on this VM, greedy single-change iterations it1–it20.
All AUCs are sandbox validation ROC-AUC unless stated. Source: results.jsonl,
results_hp.jsonl, README.md iteration log.

## Final champion

- 60k probe champion (it17_epochs8): deep-only MLP, crosses ON, hidden 128,
  dropout 0.1, lr 0.001, epochs 8, batch 1024, cross-layers 2 / cross-rank 16
  (inert in deep-only mode) — best val AUC 0.8155 @60k.
- The it11 config (same, epochs 6) scored 0.8151 @60k and is the only config
  with 150k HP confirmation: seed 0 = 0.8253, seed 1 = 0.8261, mean 0.8257 @150k.
- Best parallel DCN-v2 config (it4): cross-layers 2, cross-rank 16, hidden 256,
  parallel mode — 0.8118 @60k. The cross network never beat its own deep tower.

## Verified gains (all single-seed 60k probes; seed noise ±0.004)

1. Cross-layers 2 > 3 > 4: 0.8095 (it2) > 0.8038 (it1) > 0.7980 (it3).
   Shallower explicit crossing helps; deeper stacking is dead both ways.
2. Low cross-rank is regularisation, not a compromise — monotone harm from
   added cross capacity: rank 16 = 0.8118 (it4) > rank 32 = 0.8095 (it2) >
   rank 64 = 0.8017 (it5) > full rank = 0.7775 (it6, train BCE collapsed to
   0.058 while val AUC fell — classic overfit).
3. Hidden 128 > 256 > 512 (deep-only): 0.8151 (it11) > 0.8122 (it9) >
   0.8110 (it10). Smaller deep tower wins; capacity is not the bottleneck.
4. Engineered crosses in the input carry this path too: crosses off =
   0.8001 (it20) vs 0.8155 with crosses (it17), Δ −0.0154 — the largest
   single ablation effect on the path, consistent with the retrieval
   path's verified crosses signal.

## The central negative result

- The DCN cross branch adds nothing over a plain MLP on this feature
  surface. Branch ablations on the it4 config: deep-only 0.8122 (it9) ≈
  parallel 0.8118 (it4) > stacked 0.8087 (it7) > cross-only 0.7978 (it8).
  The engineered 49 crosses already in the input plus the MLP subsume the
  explicit cross network. The path's best model is a small deep-only MLP,
  not a DCN — the DCN-v2 hypothesis is falsified as an architecture gain here.

## Dead ends (with numbers, do not re-walk)

- Cross-layers 4: 0.7980, −0.0115 vs champion (it3). Cross depth closed.
- Cross-rank 64: 0.8017, −0.0101 (it5); full rank: 0.7775, −0.0343 (it6).
  Rank axis closed.
- Stacked mode: 0.8087, −0.0031 (it7). Parallel concat beats feeding cross
  output through the deep tower.
- Cross-only: 0.7978, −0.0140 (it8). Cross branch alone is weak.
- Hidden 512: 0.8110, −0.0012 vs it9 (it10). Hidden axis closed at 128.
- Dropout 0.0: 0.8140, −0.0011 (it12); dropout 0.2: 0.8145, −0.0006 (it13).
  Dropout 0.1 confirmed.
- lr 0.0005: 0.8118, −0.0033 (it14, still rising at epoch 5 — undertrains);
  lr 0.002: 0.8131, −0.0020 (it15). lr 0.001 confirmed.
- Epochs 4: 0.8138, −0.0013 (it16); epochs 8: 0.8155, +0.0004 noise (it17).
  Epochs axis closed; 6–8 equivalent.
- Batch 512: 0.8142, −0.0013 (it18); batch 2048: 0.8134, −0.0021 (it19).
  Batch 1024 confirmed.
- Crosses off: 0.8001, −0.0154 (it20). Never drop the engineered crosses.

## Seed-noise discipline

- Seed variance at 60k is ±0.004 (retrieval path measurement) — every
  "gain" on this path except the crosses ablation and the rank/depth
  collapses is inside that band. Per the keep rule, 60k probes are
  candidates only; adoption requires 2-seed 150k HP confirmation
  (mean Δ ≥ +0.0003, both seeds non-negative). Only the it11 config has
  that confirmation, and it ties the retrieval champion rather than
  beating it.

## Machine / environment quirks

- VM silent kills hit it3, it7, it9, it11, it12, it13, it14, it16, it17 and
  the first it20 attempt: detached runs died with no traceback, no results
  line, log stopping mid-training (it20 attempt 1 stopped right after the
  loaded line). Fixed seed reproduces completed epochs exactly on relaunch
  in every case — an environment reaper, not a code bug. Relaunch fresh
  with the identical config; do not debug the code first.
- Runs are short (~25–60s at 60k) and CPU-only; TORCH_THREADS default 2.

## Compliance notes (held throughout)

- Every statistic from the fit window only; predictions row-independent;
  probability averaging only for ensembles; no request_id, no cross-row
  features, no test statistics; CPU-only on this VM; no Modal/Kaggle jobs;
  nothing submitted to Kaggle (total submission ban held).
