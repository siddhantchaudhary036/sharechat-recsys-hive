# Dream pass — both Muse paths, before the DCN×TabM blend path
_2026-11-24 ~12:00 IST. Written at Siddhant's order, before blend iteration 1._

## What the two completed paths actually established

**Retrieval path (complete, it30).** Champion: crosses + TabR, warm0 —
0.8136 @60k, 0.8256/0.8259 @150k (mean 0.8258). The retrieval head itself
is worth ≈ 0 (frozen-encoder control: retrieval ≤ plain MLP). What paid:
the 49 engineered user×video crosses, seed-bagging (+0.0067 @60k), and
scale. What died: warm pre-training (monotone harm), ID embeddings,
kNN-as-feature (−0.004), PLE encodings on this surface, emb 128/256.

**DCN-v2 path (complete, it20).** Champion: it17 — deep-only MLP,
hidden 128, dropout 0.1, lr 0.001, epochs 8 — 0.8155 @60k,
0.8253/0.8261 @150k (mean 0.8257). The DCN cross branch is worth nothing
over the engineered crosses (cross-only 0.7978; deep-only ≈ parallel).
The crosses-off ablation (it20) prices the engineered crosses at
**+0.015** inside an NN — the largest single verified effect on either
path. Every architecture axis closed: hidden 128 > 256 > 512,
dropout 0.1, lr 0.001, batch 1024, rank 16 > 32 > 64 > full.

**Cross-path verdict.** Two unrelated heads (retrieval attention,
DCN cross network) converge to the same 0.8257–0.8258 at 150k on the
same feature surface (standardised numerics + embedding geometry +
49 crosses). The surface is the ceiling, not the head. Both paths'
solo numbers sit ~0.013 below TabM's fold scores — and TabM's surface
is genuinely different (see below), which is the entire case for this
blend path.

## The other leg: nn-pipeline's TabM (c5)

- c5 = TabM k32 × 3×512, PLE 32 bins, engineered crosses, adapter init;
  fold OOF = mean of seeds [0,1] at fixed epoch 4. Delivered OOFs in
  `out/nn/deliver/` on the Lenovo (pulled to this folder, sha256
  verified against MANIFEST): **K1 0.83848, V1 0.83882, K3 0.84030,
  V2 0.84034 — 4-fold mean 0.83949.**
- Its surface differs from the DCN surface in kind, not degree:
  PLE quantile encodings (vs standardisation), raw embedding vectors
  with learned 32→16 projections (vs geometry-only), categorical
  embeddings (vs none), 147 interaction features (dots + cosines +
  latents, vs 98), counter-rate and lag-diff blocks, time-age features.
- Measured inside nn-pipeline: TabM config variants correlate
  0.995–0.999 with each other (config bags are dead; seed bags only),
  and its blend headroom vs sid's XGB has already shrunk to ~+0.0003.
  The open slot in their ensemble is a structurally different NN —
  they have designed one (NN2 "PairTower", 2026-11-24, not yet run;
  expected logit corr 0.93–0.96, blend +0.0004..+0.0012, bar = beat
  c5 at 4 seeds, 0.84076 on V2).
- Their protocol findings this path adopts: walk-forward folds
  K1/V1/K3/V2 (fit 0–600k/800k/1.0M/1.15M, valid = the tail);
  keep rule = mean paired Δ ≥ +0.0003 AND ≥ 3/4 folds; V2 alone
  predicts the 4-fold verdict (14/15 sign agreement) → screen on V2,
  confirm on all four.

## Why DCN×TabM is worth 20 iterations

- DCN is a different model family AND a different encoding from TabM,
  trained on a subset of the surface TabM sees. Its predictions should
  correlate with c5 well below the 0.995 config-bag level; the
  retrieval-path XGB study showed a different-view NN at Pearson
  ~0.82–0.90, and even same-surface NNs at ~0.89.
- DCN has never been trained above 150k rows. On fold fits
  (600k–1.15M rows) its solo score should climb well past 0.826 —
  how far is itself an open measurement this path makes.
- Cost is asymmetric in our favour: c5's OOFs already exist (free),
  DCN fold training is CPU-cheap on the HP (~6–20 min/fold), and
  every blend evaluation is seconds. Twenty iterations buy a full
  map: solo strength, correlation, weight transfer, seed bags,
  decorrelation variants.
- Honest prior: if DCN's fold solo lands ~0.833–0.837 at corr ~0.95,
  expect +0.0005..+0.0015 over c5. If corr comes in ≥ 0.99 (both
  models are, underneath, reading the same crosses), the gain
  collapses to seed-bag levels (~+0.0003) and the path should say so
  early — the V2 screen (it1) answers this first.

## Allocation

- All 20 iterations to the blend path (this folder). Retrieval and
  DCN-v2 paths stay closed; their champions are inputs, not projects.
- HP = DCN fold training (queue kept full). VM = blend evaluation,
  bookkeeping, 60k-scale sanity probes only.
- Nothing is submitted. If the blend clears the keep rule on 4 folds,
  the path ends by preparing blended OOFs + a DCN full-train refit +
  blended test predictions for Siddhant to submit himself.
