# Creative architectures: is there anything left? (2026-11-24 22:30 IST, Claude Code)

Question (Siddhant): beyond the DCN, is there a weird or creative model that could still add to the blend?

## Short answer

Not much. The hive's own numbers cap what any new model can add:
- Linear blend ≈ 0.8405 (4-fold). TabM at M=4 vs M=2 moves the V2 Caruana by **+0.00002** (legs2_diag.json).
- XGB boosted on top of the transformer's logit finds **+0.00009 to +0.00021** left (LOG ~L981).
- Every new NN head on these rows: ~0.004 below TabM, corr 0.97, ~0 weight (LESSONS step 8).
- The feature side is closed: watcher prototypes -0.00001, linear embedding score -0.00013, bilinear dead, item/author TE
  already in XGB (LOG #1442, #1382).

So every idea below is worth **+0.0000 to +0.0005 in blend AUC** if it works. The -0.0055 CV->public gap is ten
times bigger than any of them.

## Candidates that are genuinely different (ranked by expected blend gain per hour)

| # | Idea | Mechanism | Evidence | Expected blend gain | Cost |
|---|---|---|---|---|---|
| 1 | **Recency / window-shift copies** of XGB and TabM | same model, trained weighted toward the latest hours (half-life 24h) or on the last ~60% of the window | drift proxy: hl24 **+0.00056, 3/4** (LOG 23:30, unverified); KKBox 1st-3rd: 6 window shifts +0.005; EB-NeRD 1st: latest-week retrain +0.010 | +0.0002 to +0.0006 | 6-8h; 1 XGB + 1 TabM GPU run. **Owned by the drift path** |
| 2 | **Level-2 stacker** | shallow GBDT on leg logits + \|xgb-tabm\|, hour, top-author, null-emb flags; fit on 3 valid windows, scored on the 4th | TalkingData 3rd: +0.0005 (largest single gain); EB-NeRD 1st used one. Against: flat segment gap, refit-vs-fold confidence mismatch | +0.0000 to +0.0005 | 3h CPU. Siddhant's endgame step 2 |
| 3 | **TabICLv2** (tabular foundation model, in-context learning) | no training: a pretrained transformer reads the most recent N train rows as context and predicts each row | 1M rows x 500 features in ~450 s, <50 GB GPU; beats RealTabPFN-2.5 above 20k rows (arXiv 2602.11139). No CTR, no time-split, no GBDT comparison at this size | +0.0000 to +0.0005; solo guess 0.825-0.835 | 8-10h, ~2h H100 (~$8). Top ~150 XGB-gain columns. **Same legal risk as TabR** (research/retrieval-legality.md) |
| 4 | **FFM over XGB leaf indices** ("3 Idiots", Criteo 2014 1st) | 30-50 trees (depth 6-7), each tree's leaf ID is a field; field-aware factorisation over leaves + 16 cats | Criteo: leaves worth ~+0.001 logloss; Outbrain 3rd: no single-model gain | +0.0000 to +0.0003 | 5h CPU |
| 5 | DCN-T (work/dcn/PLAN.md) | gated cross network on c5's tokens | dense-data benchmarks: cross ≈ 0 (TabReD, TabM paper) | +0.0000 to +0.0001 | $0.7 to a verdict |

## Checked and dropped

- Residual hybrid (NN with XGB logit as offset): measured +0.0005 over TabM alone, below plain blending.
- PEPNet / MoE gating: its gains come from user and item ID priors. Our users are unseen, and the TabM gap is flat across segments.
- Item/author graph propagation (LightGCN, label propagation): TE and watcher prototypes already measured ~0; new users have no node.
- ModernNCA / TabR: TabReD ranks retrieval below MLP-PLR on time splits; our TabR leg reached 0.836 at corr 0.97.
- T-MLP, NODE, GRANDE: more MLP heads on the same rows; GRANDE was tested only on small data.
- Counter extrapolation: counters cycle every 12h, they do not trend (drift path).

## Correction to the research agent's report

It claimed "2-seed TabM lifts the blend 0.84055 -> 0.84147 (+0.0009)". That is wrong: 0.84147 is the V2-only Caruana,
0.84055 is the 4-fold mean. M=4 adds **+0.00002** (legs2_diag.json `TabM 4 seeds/auc` 0.84149 vs `TabM 2 seeds/auc` 0.84147).

## Sources

- Hive: LOG.md (~L981 residual probe, #1382, #1442, 23:30 drift entry), LESSONS.md (nn-pipeline step 8),
  work/merge/results/legs2_diag.json, research/retrieval-legality.md.
- Local library: research/sources/04-kaggle-ctr (KKBox, Criteo 3 Idiots), 06-nn-methods/tabular-dl (TabReD, TabM).
- Web: TabICLv2 https://arxiv.org/html/2602.11139 ; TabPFN-2.5 https://arxiv.org/abs/2511.08667 ;
  LoCalPFN https://arxiv.org/abs/2406.05207 ; T-MLP https://arxiv.org/abs/2407.09790 ; PEPNet https://arxiv.org/abs/2302.01115 ;
  NVIDIA stacking write-up https://developer.nvidia.com/blog/grandmaster-pro-tip-winning-first-place-in-a-kaggle-competition-with-stacking-using-cuml/
