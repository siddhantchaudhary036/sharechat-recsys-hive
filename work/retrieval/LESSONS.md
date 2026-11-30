# Retrieval path — LESSONS (final, at it30 completion, 2026-11-24)

Path: TabR/ModernNCA-style retrieval (warm MLP encoder + kNN retrieval head, BPR 0.3)
over the ShareChat sandbox view, CPU-only, greedy single-change iterations it1–it30.
All AUCs are sandbox validation ROC-AUC unless stated. Source: results.jsonl,
results_hp.jsonl (local copy stale at 2026-11-23 18:28 — see Machine quirks),
README.md iteration log, DREAM_PASS_20261123.md.

## Final champion

- 60k champion (it22_warm0, replicated exactly by it30): crosses + retrieval,
  emb_dim 64, hidden 256, lr 0.001, epochs 6, queries-per-epoch 48000,
  bank 24000, k 50, bpr 0.3, mode tabr, warm-epochs 0 — best val AUC 0.8136.
- Best at each scale: 60k single model 0.8136 (it22/it30); 60k 3-seed
  probability bag 0.8122 (ens3_seed012_60k, it5 recipe); 150k 0.8224
  (hp-scale150k, warm4 recipe; main-chat/HP reports warm0 at 150k
  0.8256/0.8259 over 2 seeds — not in the local results_hp.jsonl);
  240k retrieval 0.8142 with its warm MLP at 0.8168 (it6).

## Verified gains

1. Crosses (49 off-diagonal embedding crosses): +0.009, and the gain lands in
   the ENCODER, not the head (it5: warm MLP 0.7986→0.8079; head 0.8028).
2. Scale is the biggest lever: 60k→150k +0.020 (0.8028→0.8224, hp-scale150k);
   60k→240k warm MLP +0.0089 (0.8079→0.8168, it6). Probing only at 60k
   systematically undervalues everything.
3. Seed-bagging is free and real: 3-seed probability average 0.8122,
   +0.0067 over the seed mean, +0.0024 over the best seed (inter-seed
   correlation ~0.84). Default final form of any adopted config; re-bag
   whenever the champion recipe changes. Probability averaging only —
   no rank transforms.
4. Warm-epochs is monotone DOWN: warm0 0.8136 > warm1 0.8112 > warm2 0.8097 >
   warm4 0.8051 >> warm8 0.7876 (it14, it19, it21, it22 at 60k). Less
   warm-start leaves the joint stage more to gain; warm8 actively destroys
   (−0.0175). Per main-chat/HP reports, warm0 was also confirmed at 150k
   (mean Δ +0.0020, both seeds positive) — the only recipe change to survive
   2-seed 150k confirmation.
5. Queries-per-epoch down hurts: qpe 24000 = 0.8088 (−0.0048, it29).
   Per-epoch training volume matters; do not shrink it to save time.

## The central negative result

- The retrieval head's marginal value over its own encoder is ≈ 0.
  Frozen-encoder head 0.7917 vs warm MLP 0.8079 (hp-freeze/it7 verdict);
  joint training at 60k −0.003..+0.003; at 150k +0.003 (hp-scale150k warm
  0.8195 vs full 0.8224); at 240k the head (0.8142) trails its warm MLP
  (0.8168). TabReD predicted this: on time-split tabular data, retrieval
  models are no better than an MLP. The path's product is a strong
  MLP-family encoder leg, not a retrieval model.

## Dead ends (with numbers, do not re-walk)

- kNN target-mean as an input feature (Home Credit copy): 0.8012 vs 0.8051
  champion = −0.004, REJECTED (hp-knnfeat/it9). The kNN feature alone scores
  0.7880 — real signal, but redundant with the raw latents already in view.
- PLE/quantile-binned encoder numerics (16 bins, dim 8): 0.8044, −0.0007,
  warm also down −0.0022 (it10). Dead at this scale/view.
- ID embeddings: 0.7976, −0.0036 vs it3 (it4). Dead hive-wide.
- Hidden 512: +0.0005 noise on warm4 (it11, warm fell −0.0061); −0.0025 on
  warm0 (it26). Encoder capacity is not the bottleneck.
- emb_dim: 128 was a +0.0050 single-seed candidate on warm4 (it15) and 256
  was worse (0.8076, it17), but emb128 does NOT stack: +warm2 = 0.8084
  (it20, below both parents) and on warm0 = 0.8084, −0.0052 REJECTED (it23).
  Candidate levers are not additive — test combinations explicitly, expect
  interference.
- LR axis closed both ways on both bases: 0.0005 +0.0020 noise (it16) /
  −0.0003 tie on warm0 (it25); 0.002 −0.0010 (it18) / −0.0042 rejected on
  warm0 (it24). lr 0.001 stands.
- Epochs axis closed on warm0: 8 = 0.8129 (−0.0007, decays to 0.8007 by
  epoch 7 — longer training overfits), 4 = 0.8126 (−0.0010). Epochs 6 stands.
- qpe up is untestable at 60k: train.py caps queries-per-epoch at
  n_fit = 0.8 × rows = 48000 (line 276, min(queries_per_epoch, n_fit)), so
  it30's qpe 96000 saturated and exactly replicated it22 (identical hist,
  0.8136). A real qpe-up test needs more rows.
- Killed without running (dream pass 2026-11-23): k/tau/mode sweeps on the
  retrieval head, BPR ablation, PCA whitening, id-freq except into a
  genuinely idle slot.

## Erratum — drop-id-numerics was a NO-OP

- --drop-id-numerics changed nothing in any run: feature5/18/24 are String
  dtype in the parquet and the loader only admits numeric dtypes, so the raw
  IDs were never in the 724-column matrix. it8's +0.0023 over it5 was NOT an
  ID effect (warm MLPs identical at 0.8079); it came from the retrieval
  stage's chunked Bank.topk merge changing neighbour tie-breaking.
  hp-dropids150k runs were exact duplicates of hp-scale150k — wasted slots
  that at least proved the pipeline is deterministic.
- Lesson: verify a feature is actually IN the matrix before ablating it.
  The audit claim that motivated it8 rested on a wrong schema belief.

## Seed-noise discipline

- Seed variance at 60k is ±0.004 (seeds 0.8028 / 0.8038 / 0.8098) — 13× the
  original +0.0003 keep threshold. Single-seed 60k probes mostly measure
  luck. Rule adopted by the 2026-11-23 dream pass: a 60k probe is only a
  CANDIDATE; adoption requires 2-seed 150k confirmation on the HP
  (mean Δ ≥ +0.0003, both seeds non-negative).
- Determinism check: it30 exactly replicated it22's full history, and the
  duplicate hp-dropids runs exactly replicated hp-scale150k — same-seed
  paired deltas are meaningful; cross-seed comparisons are not.

## Machine / environment quirks

- VM silent kills: detached setsid/nohup train.py runs repeatedly died with
  no traceback, no OOM in the journal, and no results line — it7 ×4 (closed
  by Siddhant, verdict taken from the HP copy), it9 during its ~144s kNN
  phase, it12 ×4 (moved to the HP as hp-drift), it30 attempt 1. Pattern
  looks like an environment/session reaper, not code. Defences that worked:
  warm checkpoints saved before stage 2 (a stage-2 crash never burns
  stage 1), and caching the kNN-feature computation to ckpts/ so a relaunch
  skips the vulnerable phase.
- Bank OOM (fixed): predicting against a 96k bank materialised a 3.1 GB
  similarity matrix; fixed by scanning the bank in slices with a running
  top-k merge in retrieval_model.py. Do not regress this.
- Local results_hp.jsonl is stale (2026-11-23 18:28): it contains no
  hp-drift line (it12's late-window drift verdict was still HP/main-chat
  owned at wrap-up) and no warm0-150k lines. Treat HP results reported via
  the main chat as evidence, but re-copy the file before citing them as
  local records.
- Repo sync to the Lenovo clone repeatedly failed on SSH host-key
  verification via the Tailscale proxy route; local iteration continued
  and sync was deferred, per the grinder rules.

## Compliance notes (held throughout)

- Bank and every statistic/vocabulary from the fit window only; predictions
  row-independent; ensembles by probability averaging only; CPU-only on
  this VM; nothing submitted to Kaggle by this path (submission ban held);
  no blending with other paths' models.
