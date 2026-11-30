# TabR deep research (web, 25 Nov 2026 ~02:30 IST, Claude Code sub-agent; repo untouched by the agent)

Brief: raise TabR solo AUC and/or its blend value under our time split and legality rules. Effect numbers marked
[est] are the agent's extrapolations, not reported results. Citations are the agent's; one is unverified (flagged).

## Core finding
- **Retrieval models lose most of their edge on time-split data.**
  - TabReD Table 3 ranks TabR 6.0 and ModernNCA 5.6, vs MLP-PLR ensemble 2.4 and XGB 2.9
    (arxiv 2406.19380).
  - Cai & Ye (ICML 2025, arxiv 2502.20260) trace the loss to training lag and to training candidates that do not
    match deployment.
- **The TabR authors' rule: training-time retrieval must mimic deployment** (App. A.1.3 / B, arxiv 2307.14338).
  - For time-ordered data that means past-only candidates.
  - One dataset's gains came from attention on near-copies of the query (~35% of the weight).
- **The story that fits our data:**
  - Our near-uniform attention, our corr 0.98 with TabM, and our analysis (the disagreement is noise) all point one
    way.
  - In training the context is either easy (same-user or near-duplicate neighbours) or uninformative, so the head
    learns MLP behaviour.
  - Changing what the context contains is worth more than changing the encoder.

## Ranked ideas (expected blend gain per hour)
1. **User-disjoint, past-only-with-gap training candidates.**
   - Rule: a train query at time t sees only rows with a different user and time < t - g, with g ~ U(0, 3 days).
   - Keep the full bank at inference.
   - First run a free diagnostic: same-user share of the top-50 and the time gap, train vs valid queries.
   - Evidence: TabR App. B. Cai & Ye: lag reduction +2.63% for ModernNCA, the largest of the models compared.
   - Expected: [+0.0005..+0.002 solo, lower corr]. Masking change, < 1 A10G-h.
   - Legal: user id + time on train rows. Never request_id, not even for exclusion.
2. **Residual retrieval with XGB as a fixed offset.**
   - Logit = z_xgb + f(x, context); neighbour value = r_i = y_i - sigma(z_xgb_i).
   - Use OOF XGB for train rows and the full-fit XGB at test.
   - A local corrector of XGB's errors: the most direct route to uncorrelated errors.
   - Judge on blend gain only. [blend +0.0002..+0.0008 if it works]. ~1 GPU-h.
   - Risk: OOF vs full-fit mismatch.
   - The agent cited a "RAGBoost, NeurIPS 2026" poster as the nearest analogue: UNVERIFIED, treat as no evidence.
     The rest is stacking theory.
3. **A second, fixed retrieval view (multi-view context).**
   - Keep the learned key and add a frozen-space top-k context with its own attention block.
   - Candidate spaces:
     - (a) cosine on the precomputed video / user embeddings, i.e. collaborative filtering;
     - (b) XGB leaf co-occurrence (hashed leaf one-hots).
   - Evidence: LoCalPFN (2406.05207) and TabDPT (2410.18164): retrieval vs none matters more than the space.
   - Counter-evidence: plain raw-space kNN over all features is worst (TabR Table 3). Use structured subspaces.
   - Expected: [+0.000..+0.001 solo, lower corr].
4. **Item / author field-match context (RIM, KDD 2021, arxiv 2108.05252).**
   - The most recent 32 train rows with the same item or author, with their labels and time gaps.
   - Check the share of test items seen in train first.
   - Our analysis: TabR already wins only on unseen authors, so the value may be small.
5. **Periodic time embedding** (daily / weekly Fourier terms, no trend term).
   - Cai & Ye Table 12: TabR +0.52% avg on TabReD, HomeCredit 0.8342 -> 0.8426.
   - Smaller here: we already have hour of day (feature3). It also lifts the other NNs.
6. **Neighbour time-gap embedding in the value** + a learned recency bias in the attention. Only together with #1.
7. **Fix the near-uniform attention.**
   - Options: a learnable inverse temperature initialised high; an L2-logit label vote next to the MHA; a
     ModernNCA soft-NN vote as an auxiliary output.
   - Evidence: ModernNCA soft-NN beats hard kNN (rank 3.19 -> 2.96); cosine is best for classification
     (2.11 vs 2.59).
8. **Key-only feature selection.**
   - Build the key from the top 100-200 features by XGB gain, or drop features that drift between early and late
     TRAIN; keep all features for the head.
   - Evidence: the TabReD authors suspect noisy or multicollinear features hurt neighbour choice; our +448-d run
     lost 0.0024.
   - Drift selection must use train-early vs train-late only; train vs test is forbidden.
9. **ModernNCA as the retriever.**
   - Beats TabR on 123 / 300 datasets at ~half the cost; TabReD 5.6 vs 6.0.
   - TabArena: it overfits validation in greedy ensembles.
   - Its vote-based output may decorrelate.
10. **BatchEnsemble / TabM heads on TabR (MNCA-ens).** Solo +0.0005..0.001 [est], but pulls toward TabM: low blend
    value.
11. **TabR OOF prediction as a stacker input**, not neighbour means into XGB.
    - TabR App. A.5: raw neighbour-mean features into XGB were negative.
    - Otto 2nd place and Deotte 2025: kNN OOF as a level-1/2 meta-feature.
12. **Decorrelation penalty / negative correlation learning.**
    - Vision-only evidence.
    - Conflicts with the hive rule "never trade standalone AUC for blend diversity". Last resort.
13. **Snapshot ensembling:** self-correlated, skip.
14. **Bank refresh with the most recent labelled rows at submission time.** Near-free. A refit question for Siddhant.
15. **Retrieval foundation models** (TabDPT, LoCalPFN, TabPFN-2.5).
    - GPU-heavy; PCA to <= 100 features; solo likely well below 0.84. Speculative.
    - Legal only if test rows never form context for each other.

## Illegal / dead
- **Illegal:**
  - request_id in any form, including excluding siblings by request_id;
  - test rows in the bank, or test-to-test context in in-context models;
  - drift or adversarial-validation selection that uses test features;
  - pseudo-labels; test statistics.
- **Dead (ours):** paper-faithful TabR (-0.0017..-0.0029); raw embeddings + cats as inputs (-0.0024);
  self-exclusion alone (0); fixing defects for blend value (gate -0.00001 / 0.00000).
- **Dead (literature):**
  - raw all-feature kNN;
  - neighbour-mean features into XGB;
  - retrieval on time splits without protocol fixes;
  - more TabM-style ensembling of TabR;
  - trend time embeddings on an out-of-range test window.

## Note on the gate
The agent suggested "4-fold keep rule". That rule is superseded (Siddhant 25 Nov 00:45): V2 only, +0.0003, Caruana
picked on V2 rows [1.15M, 1,343,819) and scored on [1,343,819, N).
