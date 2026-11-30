# tabr path - dream pass (Claude Code, 25 Nov 2026 ~02:30 IST, Siddhant's request)

Re-read: work/tabr/ (sandbox A0-A10, GPU screen, gate scripts), LOG 24 Nov 18:25 (merge-2 TabR), LOG 25 Nov 00:40
(tabr verdict), work/retrieval/ (Muse's it1-it30), research/retrieval-legality.md, RESEARCH.md.
This is a path-level review. The hive's dreaming pass (allocation only) is separate and counter-driven (STATUS.md).

## 1. Timeline and numbers

| when | step | result |
|---|---|---|
| 23 Nov - 24 Nov 07:30 | Muse retrieval path, 30 iterations, sandbox (first-N rows) | 150k rows 0.8258; never on the merge folds |
| 24 Nov 16:50-18:25 | merge-2: Muse recipe on merge folds (krishna, ~$1.3) | 4-fold 0.83592; Caruana weight 0 |
| 24 Nov 18:15-23:00 | tabr claim, CPU sandbox (2 local folds, 150k/60k) | fixes 1-3 +0.00206 (2/2); 2-seed bag +0.0012; paper arch -0.0017; emb+cats -0.0024 |
| 24 Nov 23:39-00:23 | GPU screen, merge folds K3+V2, 2 seeds (bruno, ~$0.9) | solo 0.83904 / 0.83932 (+0.0022 / +0.0024) |
| 25 Nov 00:35 | H2 gate (+0.0002 bar, declared first) | base4+tabr2 0.84138 vs 0.84139, weight 0.02: FAIL |
| 25 Nov 01:30 | V2-half protocol (Siddhant 00:45 rule) | 0.84154 = 0.84154, weight 0: same verdict |
| 25 Nov 02:03 | FULL fit (Siddhant: keep test preds for later ensembles) | running |
| 25 Nov 02:20 | V2 segment / disagreement analysis (analysis_v2.py) | see section 3 |

## 2. What paid off, where the hours died

Paid off:
- **The 2-fold GPU screen before scaling.** ~$0.9 bought a firm "no". Scaling on solo gains alone would have cost
  ~$8-10 for zero blend value.
- **Pre-declared gate and epoch.** Nobody had to argue about epoch 3 vs 5 or about which holdout counts.
- **The seed-noise check (one extra arm).** It showed the fold splits in A2/A3 were real fold differences, not noise
  (same-config seeds differ by 0.00002-0.0005). That stopped me from chasing noise.
- **Cheap verification code:** the CPU end-to-end test caught the batch-shape dependence of float32 kNN
  (0.016 prediction swings). It now uses float64 search at test time. That is a compliance fix, not cosmetics.

Hours died:
- **CPU sandbox throughput.** The exact kNN on CPU costs ~0.5 s per 512 queries at a 150-200k bank. 1 arm = 16-40 min.
  - A numba kernel did not beat BLAS.
  - 4 of 11 arms crashed on memory: another agent's job shared the PC, and the bank embed chunk was 0.8 GB.
- **Paper-faithful TabR (A4, A5, A7):** ~2 h of CPU for -0.0017..-0.0029. The research said "similarity function
  matters most". Our failure mode was different: the Muse attention was near-uniform, but that was not what limited
  blend value.
- **TabM inputs (raw embeddings + cats, A6):** -0.0024, overfits. The retrieval space memorises identity.

## 3. Feature analysis (V2 valid rows, analysis_v2.py, results/analysis_v2.json)

- **TabR loses to TabM almost everywhere.**
  - By user novelty: 94% of V2 users are unseen in the fit window.
  - By item / author popularity, hour block, valid-time sextile, embedding nulls, blend confidence, and top author
    vs rest: tabr2 - nn is -0.0004 .. -0.0057 in nearly every segment.
- **The one bright spot: authors never seen in the fit window** (5% of rows): tabr2 0.8069 vs nn 0.8056 (+0.0013).
  - A 10% mix gains +0.00018 there.
  - Retrieval helps cold-start creators, as expected: similar videos stand in for missing history.
  - The segment is too small to move the total.
- **TabR's disagreement with the blend is noise.**
  - Measure: d = logit(tabr2) - logit(base4) has std 0.42.
  - corr(d, base4 residual) = -0.0012 overall, -0.0014 on top-author rows, -0.0011 on the rest. Zero.
  - That is the mechanism behind the gate failure: TabR differs, but not in a way that is right more often.
- **What drives the disagreement:** the strongest feature family, 408-419 (the author-conditioned watch-history
  counters, research/day-two-eda.md), plus 54/56 and 496-515.
  - |spearman| with d is 0.17-0.24.
  - TabR re-weights the top features differently from the GBDT/NN legs, and gains nothing for it.

## 4. Heuristics that are now wrong

- "A retrieval leg is a diverse leg." It is diverse only if its retrieval space and its target carry information the
  parametric legs do not. Ours retrieves in a learned space trained on the same inputs and labels. It converges toward
  the same function (corr 0.98 after fixes).
- "Fixing a leg's defects raises its blend value." Here it raised solo +0.0022 and blend value stayed 0 (LESSONS).
- "The self-match leak is the biggest TabR bug." It was 0: the near-uniform attention muted it.
- "Bank size matters a lot." Locally +0.0010 on one of two folds; it is not the main lever at 0.84.

## 5. Allocation (effort only; content conclusions stay in LESSONS / research)

- **tabr path stays CLOSED for the merge.** The FULL-fit test preds are kept as an asset for Siddhant's later ensemble
  tries (e.g. stacking, segment-gated mixing for new authors).
- **Only reopen with a blend-first gate.**
  - Re-entry gate (V2-only rule): V2-half Caruana (pick on [1.15M, 1,343,819), score on [1,343,819, N)) must gain
    >= +0.0003.
  - Screen on V2 with 2 seeds, ~$0.5-1 per arm on an A10G.
  - Measure corr(d, residual) first: free, from preds.
  - No CPU sandbox arms: GPU screens are cheaper per answer.
- The research directions worth a screen are ranked in RESEARCH_DEEP.md (web research, 25 Nov).

## 6. Research synthesis (RESEARCH_DEEP.md) re-ranked by our own free diagnostic (diag_neighbours.py)

Diagnostic: V2 model (seed 0, ep 5), full fit bank [0, 1.15M), 3000 train vs 3000 valid queries, top-50:

| | same user | any same user | same author | same item | median gap | gap < 1 h | future nbrs | nbr label mean (pos / neg query) |
|---|---|---|---|---|---|---|---|---|
| train queries | 0.03% | 1.5% | 29.9% | 0.7% | 15.5 h | 5.2% | 49% | 0.139 / 0.045 |
| valid queries | 0.00% | 0.1% | 30.4% | 0.6% | 34.6 h | 0.1% | 0% | 0.157 / 0.044 |

- **REFUTED: "training context is easy (same-user / near-duplicate neighbours)".**
  - Same-user neighbours ~0 in both; same-author share is equal.
  - The eval context is at least as informative as the training context.
  - User-disjoint masking would do nothing: drop that half of research item 1.
- **CONFIRMED mismatch: time.**
  - Training queries draw half their neighbours from the future and sit 2x closer in time.
  - Eval queries only see the past, 1-3 days back.
  - Past-only candidates with a sampled gap (research items 1 + 6) are the only context fix our data supports.
- **Re-ranked shortlist** (screen each on V2 with 2 seeds; judge by the V2-half Caruana gain, +0.0003 keep bar):
  1. **Residual retrieval with XGB offset** (item 2): the only idea that targets the measured failure directly.
     - The failure: TabR's disagreement with the blend is uncorrelated with the blend's residual.
     - This retrieves on the residual itself.
  2. **Past-only + gap candidates, with a time-gap value embedding** (items 1, 6): fixes the measured mismatch.
     - Solo gain is likely small (Cai & Ye ModernNCA +2.6% relative is on a much larger lag).
  3. **Fixed collaborative-filtering view (embedding cosine) as a second context** (item 3a): new information.
     - The MLPs see user x video embeddings only through 49 dots.
  4. **Key-only feature selection** (item 8): the disagreement is driven by the 408-419 family; a cheap test.
- **Dropped:** user-disjoint masking (diagnostic), periodic time embedding (hour of day already a feature), TabM heads
  on TabR, snapshot ensembling, decorrelation penalties (hive rule).

## 7. Dream pass #2 (25 Nov ~12:40, Siddhant's request): reopen -> research round 3 -> N1

Timeline since pass #1 (02:30), V2 only:

| step | spend | result |
|---|---|---|
| tabr2 FULL fit (test csv, in tonight's subs) | ~$1 | test seed corr 0.99, order_diff <= 1.1e-6 |
| 4 ideas + control + B1b + combo C23 | ~$6.9 | best solo C23 0.83959 (+0.00027); blend +0.000007 / pool 0 |
| research round 3 (2 agents) + 2 CPU probes | $0 | entity recurrence 0.5-0.7%; post-blend kNN -0.00003..-0.00128 |
| N1 neighbour aggregates -> XGB | ~$0.5 | solo -0.00027; blend +0.00010 base4 / +0.000067 pool (w 0.19) |

Paid off:
- **Moving retrieval OUT of the leg and INTO the strongest leg's inputs:** N1 is the only tabr-path artefact with
  pool weight, at 1/14 the cost of the reopen screens.
- **Free CPU probes before GPU:**
  - entity recurrence killed the whole history-retrieval family (SIM / DIN / RIM / exact memory) in 2 minutes;
  - the repeat-timing check found that user repeats = request siblings, which shaped N1's +-4 h exclusion;
  - the offset+A3 logistic check proved the B1 signal existed, so its failure was a training problem.
- **A control arm inside the same container:** ctrl = the xgb leg to 0.0 max diff, so the N1 delta is clean.
Hours / money died:
- **Solo-AUC work on a zero-weight leg:** the reopen, ~$6.9. Every arm had weight 0 except B1 (negative). Lesson
  already written; this is its most expensive instance.
- **B1b retry ($0.5) before diagnosing B1:** the head-norm check that showed the collapse took 2 minutes and should
  have come first.
- **The CF arm cost 2x GPU time** for +0.00006.
Heuristics now wrong:
- "TabR's value is as a leg." Its only measured value is as a feature source (N1).
- "Same-user neighbours are rare, so training context is clean." Same-user = same request; 0.03% is small but
  nonzero, and any cross-row feature must exclude same-time rows.
- "A negative solo delta means drop it." N1 is -0.00027 solo, yet it has blend weight 0.19 and a positive delta. For
  feature additions to the strongest leg, judge on the blend.
Allocation (effort only):
- TabR-as-a-leg: closed for good.
- The N1 direction (retrieval-derived inputs) is the one live line. It is GPU-cheap (kNN 5 min per space on an L4,
  XGB 7 min).
- Full fit only with Siddhant's OK.
- Next work = analysis of N1's train/serve skew (section 8) before any new GPU.

## 8. N1 analysis (CPU, free; work/tabr/n1_analysis.py -> results/n1_analysis.json)
- **No informativeness skew:**
  - The 124 neighbour columns are as predictive on valid as on fit (mean |AUC-.5| drop +0.0002; own-row cols
    -0.0014).
  - Similarity levels are equal: video k10 0.9968 fit vs 0.9942 valid; user 0.850 vs 0.852.
  - The "fit rows see easier neighbours" hypothesis is NOT supported.
- **Time mismatch exists but is not what hurts directly:**
  - Fit-row neighbours: median |dt| 7.3 h, 54% from the future.
  - Valid-row neighbours: 15.2 h, 0% future.
- **Where the solo loss sits:**
  - By video-neighbour similarity quintile: q0-0.2 **-0.00150**, q0.2-0.4 +0.00014, q0.4-0.6 -0.00020,
    q0.6-0.8 +0.00030, q0.8-1 +0.00021.
  - N1 hurts on novel videos (no close neighbour), where the aggregates are noise, and helps on the 60% with close
    neighbours.
  - By hours after the fit end: -0.00004 (0-2 h) ... -0.00042 (9-14 h). The deficit grows with horizon, and test
    reaches 78 h.
- **What XGB used:** 8 of 124 columns carry the gain. Video-space means of feature54 (likely video length) at k10 /
  k100, plus 418, 53, 515, 430, and the user-space latent_u6_v3. 116 columns carry ~0.
- **Blend role:**
  - In the 20-leg pool N1 replaces our xgb (weight .140 -> .017) and cb (.018 -> 0).
  - Logit corr with the control is 0.9965.
  - The equal mean of all legs also gains: 0.841832 -> 0.841866 (+0.000034).

## 9. How to improve N1 (ranked by expected gain per $)
1. **Similarity gating + pruning: XGB-only, reuses the saved kNN matrices, ~$0.1-0.15 per arm.**
   - (a) Set the aggregates to NaN when the k10 similarity is below the fit-window q20, so XGB routes novel videos
     down its missing branch.
   - (b) Keep only the 8 used columns plus the 4 sim columns.
   - (c) a + b.
   - Targets the -0.0015 segment and colsample dilution: with colsample_bytree 0.5, 116 dead columns crowd the live
     ones.
2. **Lag-matched training neighbours (~$0.3):**
   - For fit rows, restrict the bank to rows older than t_q - L, with L ~ U(4 h, 40 h) to match the serving lag
     (valid 0-13 h; test 0-78 h).
   - Removes the 54%-future neighbours and should flatten the horizon decay. Needs a kNN recompute (5 min per space).
3. **Similarity-weighted aggregates (softmax kernel, learned-free temperature) instead of plain means**, plus the
   neighbour time gap as a feature. Folds into 1 or 2.
4. **New spaces:** joint user x video (CF view), and the frozen tabr2 key (a learned similarity that XGB cannot
   compute). ~$0.3.
5. **The same columns into one NN leg** (TabM c5 or Arsen's TabM raw48). A new information source for the NN
   family. Larger cost; that path's owner decides.
6. **Full fit for submission** (needs Siddhant's OK, ~$0.5):
   - test rows' neighbours from all train rows with the same +-4 h rule;
   - XGB refit on all rows at the mean best_iter (430);
   - save the booster.
   - Best done after 1 / 2 pick the variant.

## 10. Dream pass #3 + retrieval-theory pass (25 Nov ~16:00)
**Correction.**
- RESEARCH_NOVEL P1 ("videos 99% new") was wrong: exact-hash matching of rounded float vectors split near-identical
  vectors.
- By ID: item 89%, author 95%, user 5.6% of V2 rows were seen in the fit window.
- Video-space neighbours are 81% same-item rows (same-item video cosine 0.9998).
- So N1's video space = item-level temporal smoothing of features, and the n2 "content TE" = item TE.

**Theory** (why retrieval cannot add information here), each point measured:
1. **Kernel-regression view.** A retrieval head beats a parametric model only through:
   - (i) entity memory not present in the row;
   - (ii) local structure the global model misses;
   - (iii) non-stationarity carried by recent labels.
   Measured, all forward in time over XGB:
   - (i) item / author TE: -0.00007 (n3). Video-kNN TE: +0.00000 (n2). sid W1 ID TE: <= +0.00014. The rows
     already carry history counters.
   - (ii) kNN of the blend's residuals: -0.00003..-0.00128 (P2).
   - (iii) item / author trend + momentum: -0.00014 (n3).
   Entity audience affinity: -0.00002 (n3; the n2 +0.00006 was sample noise).
2. **Learned-metric collapse.** A key trained jointly with the predictor drifts toward the posterior gradient
   direction (the Short-Fukunaga optimal local metric for kNN), so retrieval becomes a smoothed copy of the
   parametric model.
   - Measured: TabR logit corr 0.98-0.996 with TabM / XGB, and disagreement = noise.
3. **Rare-positive SNR.** With p = 0.05 and k = 50, the context holds ~2.5 positives; the label-mean SD/mean is ~0.6.
   - The label channel is mostly noise, and attention goes near-uniform.
   - Larger k turns it into TE, which is redundant (point 1).
4. **Ensemble theory** (ambiguity decomposition). A leg earns weight only with lower corr at comparable accuracy.
   - Same-feature retrieval cannot lower corr. N1's weight comes from feature-smoothing noise, not new information:
     it replaces xgb (.14 -> .017) instead of adding.

**Paid off this round:**
- Free CPU probes, 3 of them, $0. They closed the entity, trend and affinity channels before any GPU spend.
- The N1 fix batch ($0.4) showed a clean trade: solo up, blend down.

**Allocation.**
- TabR / retrieval research: CLOSED. The information channels are exhausted by direct test.
- Remaining value = realising N1 in tonight's ensemble (full fit, ~$0.5, Siddhant's OK) and its seed variance.
- New retrieval ideas should not get GPU unless they bring an information source the rows lack. None was found.
