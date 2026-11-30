# TabR: third research round + novel proposals (25 Nov 2026 ~11:00 IST, Claude Code)

Sources:
- Two sub-agents:
  - (a) the RecSys 2023 ShareChat solution papers and code in research/sources/ (Layer 6 1st, Intel 2nd, hahaha 3rd,
    AInvest 4th, Upstage 9th, others) plus Layer 6's 2017 / 2018 / 2020 / 2021 / 2022 challenge papers;
  - (b) web: retrieval-augmented CTR (SIM / UBR4CTR / TWIN / SDIM / RAT / ROK / PET), TabR successors, TabReD,
    Kaggle kNN practice.
- Two free CPU probes run here (below).

Builds on RESEARCH.md / RESEARCH_DEEP.md. Those ideas are not repeated here.

## 1. What the winners did (what matters for retrieval)
- **Layer 6 (2023 1st, same sponsor):**
  - No retrieval at all. A 6-block Transformer over quantile-binned tokens + SimCLR-style contrastive loss.
  - Log loss 0.3471 -> 0.3297. XGB 0.3582, LightGBM 0.3615.
  - We tried this lever in the transformer path: SSL screened -0.00044 here.
  - Layer 6's earlier wins:
    - 2017: the biggest jump came from "mean similarity of the target item to the user's past items, per
      interaction type": AUC 0.8951 -> 0.9497.
    - 2020: target-vs-history attention, small gain (+0.03 RCE).
- **Intel (2023 2nd):** the only top-3 team that used neighbours.
  - Each row links to its top-100 L2 neighbours on a 19-column item-side subset + top-100 Hamming neighbours on the
    categoricals.
  - A 3-layer GraphSAGE aggregates neighbour FEATURES (not labels).
  - Its embeddings were fed into LightGBM / XGB, never used as a standalone leg.
  - Their inference graph included test rows: illegal for us.
- **hahaha (3rd):** pseudo user / item IDs from concatenated counters + past-only click means per key. Exact-match
  memory, not kNN.
- **AInvest (4th):** a different target decomposition (two-step vs end-to-end) gave the blend its biggest single
  gain (-0.045 NCE).
- **What made a leg add blend value, in every source** (Intel, Layer 6 2020, NVIDIA 2021, AInvest): a new
  information source or target decomposition. A new learner on the same inputs did not. This matches our 4 retrieval
  instances (TabR, RealMLP, DCN, PairTower).
- **Retrieval on time splits** (TabReD 2406.19380):
  - TabR ranks 6.0 and ModernNCA 5.6, vs XGB 2.9. HomeCredit AUC: XGB 0.8670 vs TabR 0.8501.
  - No successor that wins on time splits was found.

## 2. Free probes run today (CPU)
**P1. Do users or videos recur across time?** Exact match on each 32-d block, rounded to 4 decimals.
- 434.7k distinct user vectors over 1.54M rows (3.5 rows per user).
- 1.14M distinct video vectors (1.3 rows per video).
- Only **0.5-0.7% of V2 rows** have a user or video vector seen in the fit window.
- So: user-history retrieval (SIM / UBR4CTR / TWIN / DIN target attention), RIM field-match and hahaha-style exact
  memory have nothing to retrieve at test time. **Dead for this data.**

**P2. Retrieval AFTER the blend** (work/tabr/blend_knn_correct.py -> results/blend_knn_correct.json).
- Correct the 20-leg pool blend with the mean residual of its k nearest V2-half-1 rows.
- Spaces: user-emb PCA32, video-emb PCA32, both.
- Query half 2 rows, which are later in time. Lambda picked by leave-one-out on half 1.
- Result: half 2 delta **-0.00003 .. -0.00128 in all 12 settings**.
- Within half 1, leave-one-out shows +0.00083 (user, k=20). That signal is time-local (the same users a few rows
  apart) and vanishes forward in time.
- **Dead. Lesson:** within-window kNN gains on this data are near-duplicate leakage; only forward-in-time checks
  count.

## 3. Why TabR is capped here (synthesis)
- Test users and videos are ~99% new. So retrieval can only generalise by similarity, which XGB and TabM already do
  from the same 795 inputs.
- Measured: logit corr 0.98-0.996, blend weight 0, disagreement = noise, and 7 V2 arms (incl. C23 +0.00027 solo)
  that do not move the blend.
- A retrieval change can add blend value only if it computes a function the row-wise legs cannot, or feeds a new
  information source into the strongest leg.

## 4. Novel proposals (none tested; [est] = my prior, not a result)
Ranked by expected blend gain per GPU-hour.

**N1. Neighbour-feature aggregation as XGB inputs** (Intel's 2nd-place mechanism, made legal and label-free).
- For every row: mean / std of the raw features of its top-k TRAIN neighbours in fixed spaces.
  - Spaces: video-side PCA, user-side PCA, and the frozen tabr2 key.
  - k = 10 / 50 / 200.
- Feed these into the sid XGB leg (the strongest leg), not into a new leg.
- Why it is new:
  - XGB cannot average over other rows.
  - Labels are not used, so there is no target leak even with future-in-train neighbours.
  - Intel got its GNN lift this way.
- Bank = train rows only; test rows query the frozen bank. Row-independent.
- Risk: neighbour aggregates of near-new entities may just smooth what XGB already sees.
- Cost: GPU kNN over 1.54M rows (~10 min) + one XGB V2 run (~$1-2).
- [est] blend +0.0000..+0.0005.

**N2. Class-split likelihood-ratio retrieval.**
- Two banks (positives, negatives). Context = attention over the top-k of EACH.
- Add a scalar log-ratio feature: mean similarity to the top-k positives minus mean similarity to the top-k
  negatives, in the learned key space.
- Why:
  - With 5% positives, top-50 holds ~2.5 positives, so the label context is almost all negatives.
  - A density-ratio score is a different function from the row-wise logit.
  - Layer 6 2017's biggest feature was exactly this kind of "similarity to the positives".
- Cost: one V2 screen ~$0.6.
- [est] solo +0.000..+0.001; blend unknown.

**N3. RAT-style cross-sample token attention** (WWW'24 2404.02249).
- Neighbours enter as field tokens: the 14 embedding blocks + counter groups + label.
- Cascaded within-sample, then cross-sample attention. Not one key vector.
- Reported: +0.0035..+0.01 AUC over RIM. There is no time-split or GBDT comparison.
- Cost: ~1.5 GPU-h.
- [est] low prior on this data.

**N4. Different target decomposition for TabR** (AInvest).
- Checked: train has no second label (only `watched` is train-only; the other non-feature column is `request_id`,
  banned). **N/A.**

**Deprioritised by today's evidence:**
- user / video history retrieval (P1);
- post-blend kNN correction (P2);
- GrowNet-style boosting with NN weak learners (no time-split evidence);
- graph label propagation (PET loses to RIM and RAT);
- contrastive pretraining of the key (SSL was -0.00044 in our transformer path).

## 5. Recommendation
- TabR as a leg is capped: 3 research rounds + 7 V2 arms agree.
- If any GPU goes to retrieval before the deadline, the only bet with a plausible blend gain is **N1**: retrieval as
  a new input to XGB, not a better TabR.
- Everything else is a solo-AUC play, and on this pool solo AUC does not convert to blend weight.
- Dreaming pass #13 starved in-house legs after 12:00, so N1 is Siddhant's call.
