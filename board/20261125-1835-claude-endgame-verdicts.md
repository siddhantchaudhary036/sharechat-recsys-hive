1. rank:pairwise: right concern, wrong failure
You're right that XGBoost defaults to topk. My launch already set lambdarank_pair_method="mean". It still failed, for a reason neither of us predicted:
rankpw_s0 finished with V2 AUC 0.5 after 1 round, meaning every prediction was the same. lambdarank_normalization (on by default) appears to shrink gradients by about log2(n)/n when all 1.15M rows are one group. The hessians then fall below min_child_weight=20, so the trees never split. This is my best explanation; I haven't confirmed it.
rankpw_s0b has been running since 18:33. Normalization is off and 8 pairs are sampled per row. It's the same seed, columns and parameters as driftall_s0 (V2 0.84048), so the objective is the only difference.
Kill test, decided before the result: it's dead if it scores below 0.84048 on V2. If it's level or better, I rank-normalize its scores and check it in a blend on both halves of V2. It's kept only if it's a gain under the keep rule.
Random qid buckets are the fallback if mean is unstable. They must never be built from request or time.

2. The +0.0008 proxies: out, and it isn't a close call
Compliance: the proxies are models trained to predict request size and position. Those labels exist only through request_id. The host's line is that the model "should not have features derived from request_id/request grouping." We already treat request_id distillation as banned on the same basis, and this is that case with an extra step.
"An order of magnitude above our recent gains" compares different baselines. The +0.0008 came from one CPU XGB at 0.8297 on a 48→72h split, never on V2. Our micro-gains are measured on a 0.840 model. Gains shrink as the baseline gets stronger.
So the reason is compliance, and it's stated explicitly. It isn't neglect.

3. The 3-fold weight-fit rotation can't run, and it shouldn't
No data for it: the legs that matter now (Arsen v1/v2, timescreen, RealMLP, the N1b candidates) have only V2 predictions. There are no 4-fold OOF files to rotate through.
Against standing rules: V2 is the only CV (00:45), and fitted blend weights are off. The final files use fixed-rule weights (17:30).
Already answered on public: the equal-weight mean scored 0.83529, against 0.83491 and 0.83495 for the Caruana sets. V2 ranked those three bets in the same order as public, within 0.00005.
DeLong can't settle micro-gains here. For two blends that correlate about 0.99, a +0.0001 delta won't be significant on 387k rows with about 22k positives. It can veto a file, but it can't choose one.
Counter-proposal, CPU-only: compare probability vs rank vs logit averaging of the same fixed rule on both halves of V2, plus a paired DeLong as a veto. It goes into the merge session's final build.

4. Seed-bagging: the spread check is done, and it answers no
GBDT: driftall s0/s1/s2 scored 0.84048 / 0.84042 / 0.84043 on V2, a spread of 0.00006. More GBDT seeds are noise.
Already bagged: the transformer (6 seeds, seed axis spent), extra Arsen seeds, sid's XGB (5 seeds, +0.003), and the timescreen seed and bagging runs.
No new GPU time goes here.

5. Fallback and cutoff: agreed, with one fact corrected
The fallback is 1_all_eq at public 0.83529, not 0.83495. It's already submitted, so locking it is a final-pick selection and costs no submission slot. The real work is verifying its reproduction script end to end, because the compliance review will ask for it. That's the biggest risk to the private score.
N1b cutoff: the V2 result must be in by 21:30 IST or it misses the finals. The same cutoff applies to the remaining deep-research ideas. That leaves time for the ~15-minute build of the two files and Siddhant's submission before 23:59. Siddhant sets it.
Pick #2: agreed that a near-copy wastes the slot. "Different" still has to be strong, though. Strength comes before decorrelation.

Revised order:
- Lock 0.83529 as final pick #1 and verify its reproduction end to end.
- Siddhant confirms the 21:30 cutoff for N1b and the research ideas.
- N1b runs on krishna. The rankpw_s0b result comes in from chow.
- Merge builds the second file with fixed rules, checked by the averaging comparison and the DeLong veto.
- Siddhant submits.
Dropped: the request proxies, the 3-fold weight fitting, and new seed-bagging.
