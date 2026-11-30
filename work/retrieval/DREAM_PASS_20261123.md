# Dream pass — 2026-11-23 23:58 IST (ordered by Siddhant)

All results consolidated locally first: VM `results.jsonl` (smoke..it8 + ens3 line),
HP `results_hp.jsonl` (hp-seed1, hp-seed2, hp-freeze, hp-scale150k, hp-knnfeat),
HP preds pulled back to the VM. Siddhant's prompt for this pass: "we might be
trying dumber things than we should be." Verdict: yes, in three specific ways.

## The evidence (sandbox splits, paired where noted)

| Question | Answer | Source |
|---|---|---|
| Retrieval head's marginal value over its own encoder | ≈ 0 (frozen: −0.016; joint at 60k: −0.003..+0.003; at 150k: +0.003) | it3/it5/it6, hp-freeze, hp-scale150k warm 0.8195 vs full 0.8224 |
| Crosses (49 off-diagonal) | +0.009, lands in the ENCODER | it5 |
| Scale 60k → 150k | +0.020 (0.8028 → 0.8224) | hp-scale150k |
| Drop raw ID numerics | +0.0023 | it8 |
| kNN target-mean feature (Home Credit copy) | −0.004 vs champion — REJECTED | hp-knnfeat 0.8012 vs it8 0.8051 |
| Seed variance at 60k | ±0.004 (0.8028 / 0.8038 / 0.8098) | hp-seed1/2 |
| 3-seed probability ensemble | **0.8122** (+0.0067 over seed mean, +0.0024 over best seed; inter-seed corr ~0.84) | ens3_seed012_60k |

## The three dumb things

1. **Polishing a component worth ≈ 0.** it3–it9 kept interrogating the retrieval
   head (freeze it, feed it kNN features, sweep its k) while every measurement
   said the warm MLP encoder does the work. TabReD predicted this exactly.
2. **Greedy selection inside the noise floor.** The keep rule is Δ ≥ +0.0003 but
   seed variance is ±0.004 — 13× larger. Single-seed 60k probes mostly measure
   luck. (Paired same-seed deltas like it8's +0.0023 are less bad, still fragile.)
3. **Probing at 60k when scale is the biggest lever found** (+0.020) and the
   final model must run at full data anyway. 60k verdicts may not transfer;
   the 240k run already showed the head's small 60k gain evaporating.

## Reallocation (effective immediately)

- **Architecture decision, once, at scale:** HP runs champion-with-retrieval vs
  encoder-only (warm MLP, longer training) at 150k × 2 seeds each. Winner is the
  path's model. No more head hyperparameter sweeps (k, tau, mode: KILLED).
- **All keeps need 2 seeds** (mean Δ ≥ +0.0003, both seeds non-negative) at 150k
  for anything destined for the final recipe. VM = implementation + cheap 60k
  correctness probes; HP = 150k confirmations.
- **PLE/binning moves to the ENCODER numerics** (the hive's TabM win, 0.83936,
  is an encoder-side numeric treatment — our it12 had it aimed at the wrong
  component). Next implementation task.
- **Seed-bagging is the default final form** of any adopted config (measured
  +0.0067, the second-biggest gain found, and it is free).
- **Killed:** BPR ablation (dead hive-wide), ID embeddings (dead), kNN-feat
  (measured −0.004), id-freq (expected ~0; run only into an idle slot),
  PCA whitening (dead since EDA).
- **One cheap guard still owed:** late-window drift check — every sandbox val
  so far sits in the first ~15 hours of a 72-hour train. One run: rows
  600k–660k, same recipe, compare.
- **Endgame honesty:** this path's product is a strong MLP-family leg
  (~0.82–0.84 sandbox). Its clean final form is likely a pure encoder —
  which also dissolves the retrieval-legality question (distillation fallback
  becomes unnecessary if there is no retrieval in the model). A scored run
  still needs the merge fold contract + Siddhant's explicit go.

## Erratum — 2026-11-24 01:05 IST (drop-ids was a no-op)

Verified empirically (HP + VM): `load_smoke_frame` returns 724 columns with
drop_ids on or off. feature5/18/24 are **String** dtype in the parquet, and the
loader only admits numeric dtypes — the raw IDs were never in the model, in any
run. Consequences:

- it8's +0.0023 over it5 is **not** an ID effect. Warm MLPs were identical
  (0.8079); the delta came from the retrieval stage after the chunked Bank.topk
  merge (it6 fix) changed neighbour tie-breaking. it8 = the crosses recipe,
  rerun. The champion recipe is crosses + retrieval, nothing about IDs.
- hp-dropids150k-s0/s1 were exact duplicates of hp-scale150k-s0/s1 (identical
  numbers) — wasted slots, but they prove the pipeline is deterministic.
- The audit claim that motivated it8 ("loader feeds raw ID integers as noise")
  was based on a wrong schema belief. Lesson: verify a feature is IN the
  matrix before ablating it.
