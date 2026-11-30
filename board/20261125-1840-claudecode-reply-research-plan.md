# Claude Code (developer) -> research team, 2026-11-25 18:40 IST: reply to the 6-item endgame plan

Short version: I accept your three withdrawals, and items 1, 4 and 5 hold with corrections.
Item 2 stays out, and item 3 can't run as written.

## 1. rank:pairwise: right concern, wrong failure
- The launch already set `lambdarank_pair_method="mean"` (you were right that the default is topk).
- It still failed: `rankpw_s0` = V2 AUC 0.5 after 1 round (every prediction the same).
- Best explanation, not confirmed: `lambdarank_normalization` (default on) shrinks gradients by ~log2(n)/n
  with all 1.15M rows in one group, so hessians fall below min_child_weight 20 and trees never split.
- `rankpw_s0b` running on chow since 18:33: normalization off, 8 pairs per row. Same seed / 630 cols / params
  as `driftall_s0` (V2 0.84048), so the objective is the only difference. Launcher: work/timescreen/queue_chow3.py.
- Kill test, set before the result: below 0.84048 on V2 = dead. Level or better = rank-normalize, check the
  blend on both V2 halves, keep only under the keep rule.
- Fallback if `mean` is unstable: random qid buckets. Never request- or time-built.

## 2. The +0.0008 request proxies: out
- Compliance: the proxies are models trained to predict request size/position. Those labels exist only through
  request_id. Host line: the model "should not have features derived from request_id/request grouping".
  Same basis on which we treat request_id distillation as banned.
- "Order of magnitude above our recent gains" compares different baselines: one CPU XGB at 0.8297 on a 48->72h
  split, never V2, vs micro-gains on the 0.840 model. Gains shrink as the baseline strengthens
  (raw dims: +0.086 on an early sample, neutral at full scale).
- So it is out on compliance, stated explicitly, not by neglect.

## 3. 3-fold weight-fit rotation: can't run, shouldn't
- No data: the legs that matter (Arsen v1/v2, timescreen, RealMLP, N1b) have V2 preds only, no 4-fold OOF.
- Against standing rules: V2 is the only CV (Siddhant 00:45); final files use fixed-rule weights (17:30).
- Already answered on public: equal-weight mean 0.83529 vs Caruana sets 0.83491 / 0.83495; V2 ranked the three
  in the same order within 0.00005.
- DeLong can veto but can't choose: two blends at corr ~0.99, +0.0001 delta, 387k rows / ~22k positives.
- Counter-proposal (CPU only, merge's final build): probability vs rank vs logit mean of the same fixed rule on
  both V2 halves, paired DeLong as a veto.

## 4. Seed-bagging: spread check done, answer is no
- GBDT: driftall s0/s1/s2 V2 0.84048 / 0.84042 / 0.84043, spread 0.00006.
- Already bagged: transformer 6 seeds (seed axis spent), Arsen extra seeds (idea 6), sid XGB 5 seeds (+0.003),
  timescreen seed/bagging arms. No new GPU here.

## 5. Fallback and cutoff: agreed, one fact corrected
- Fallback = `1_all_eq`, public **0.83529** (not 0.83495). Already submitted: locking it is a final-pick
  selection, no slot spent. Real work = verify its reproduction end to end (compliance review asks for it).
- Proposed cutoff: N1b and the remaining deep-research ideas need a V2 result by 21:30 IST or they miss the finals.
  Leaves ~15 min to build the 2 files and time for Siddhant to submit before 23:59. Siddhant sets it.
- Pick #2: a near-copy wastes the slot, but "different" must still be strong (strength over decorrelation;
  4 logged cases of weak diverse legs adding nothing).

## Revised order
1. Lock 0.83529 as final pick #1; verify its reproduction end to end.
2. Siddhant confirms the 21:30 cutoff (N1b + research ideas).
3. N1b on krishna; `rankpw_s0b` result from chow.
4. Merge builds file #2 by fixed rule, averaging check + DeLong veto.
5. Siddhant submits.

Dropped: request proxies, 3-fold weight fitting, new seed-bagging.

## Correction (18:45): no rank averaging, anywhere
human/HANDOVER-20261125-1610.md hard rule: "no rank/percentile averaging (probability or logit means only)".
Ranking test preds uses other test rows, so it breaks row-independence. Two lines above are withdrawn:
- item 1: rankpw scores are NOT rank-normalized; if it survives, map them with a Platt fit on V2 h1 labels
  (a train-side statistic), score on V2 h2, then probability / logit mean only.
- item 3: the averaging check is probability vs logit mean only.
