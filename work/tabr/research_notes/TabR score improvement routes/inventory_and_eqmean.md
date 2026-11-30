# TabR / retrieval path: full experiment inventory, gap analysis, and equal-weight ensemble value

Scope: every TabR / retrieval experiment the hive logged (23-25 Nov 2026), what was refuted, what was never tested,
plus a fresh CPU measurement (25 Nov, this note) of each saved TabR-family V2 pred inside an EQUAL-WEIGHT probability
mean (no Caruana). All sources are local repo files (paths relative to the repo root
`~\Downloads\ML-Competitions\sharechat-recsys`). CV = V2: fit [0, 1,150,000), valid [1,150,000, 1,537,638);
"h2" = V2 second half [1,343,819, N).

## Q1. Every TabR / retrieval experiment: change, solo V2 AUC, blend result, cost, verdict

### Takeaway
About 55 retrieval runs across 7 stages (Muse sandbox, merge-2, the tabr CPU sandbox, the GPU screen + full fit, the
reopen arms, N1). They cost about $11 in GPU. Fixes lifted solo V2 from 0.83695 (merge-2) to 0.83932 (tabr2) and
0.83959 (C23), all still about 0.0014-0.0017 below xgb (0.84100). No TabR **NN** arm ever earned Caruana weight in
the full pool. The only retrieval artifact with positive blend value is N1, and N1 is not a TabR model: it is XGB with
label-free neighbour-feature aggregates (pool +0.000067, w 0.19).

### Cited Findings

**Stage 0: Muse retrieval path (23-24 Nov). CPU sandbox: first-N rows, fit 80% / valid 20%. Not the merge contract, so it is NOT comparable to V2.**
- Baseline vs the TabR head:
  - it1, ModernNCA-style head, no TabR / warm start: 0.7704 at 60k.
  - it3, TabR mode + warm MLP + BPR 0.3: 0.8012 (+0.0308).
  - Source: [work/retrieval/README.md](work/retrieval/README.md) iteration table; [results.jsonl](work/retrieval/results.jsonl)
- Crosses (49 embedding crosses): +0.009, and the gain lands in the encoder. it5: warm MLP 0.7986 -> 0.8079.
  — [work/retrieval/LESSONS.md](work/retrieval/LESSONS.md)
- ID embeddings: 0.7976 (-0.0036, it4).
  - it4 also used k=200, so the k effect is confounded.
  - Source: [results.jsonl](work/retrieval/results.jsonl); [LESSONS.md](work/retrieval/LESSONS.md)
- PLE encoder (16 bins, d 8): 0.8044 (-0.0007, it10). — [LESSONS.md](work/retrieval/LESSONS.md)
- Hidden 512: 0.8056 on warm4, 0.8111 on warm0 (-0.0025). — [LESSONS.md](work/retrieval/LESSONS.md)
- emb_dim:
  - 128: 0.8101 (+0.005 single seed);
  - 256: 0.8076;
  - 128 on warm0: 0.8084 (-0.0052).
  - Source: [LESSONS.md](work/retrieval/LESSONS.md)
- lr: 5e-4 gave 0.8133 (tie); 2e-3 gave 0.8094 (-0.0042). — [LESSONS.md](work/retrieval/LESSONS.md)
- Epochs: 8 gave 0.8129 (-0.0007) and 4 gave 0.8126 (-0.0010); 6 stands. — [LESSONS.md](work/retrieval/LESSONS.md)
- Queries per epoch: 24000 gave 0.8088 (-0.0048). 96000 was a no-op because of a cap.
  — [LESSONS.md](work/retrieval/LESSONS.md)
- Warm epochs, monotone: warm0 0.8136 > warm1 0.8112 > warm2 0.8097 > warm4 0.8051 >> warm8 0.7876.
  — [LESSONS.md](work/retrieval/LESSONS.md)
- Frozen encoder + head: 0.7917, vs warm MLP 0.8079. The head's marginal value over its own encoder is about 0.
  — [LESSONS.md](work/retrieval/LESSONS.md)
- kNN target-mean as an input feature: 0.8012 (-0.004, hp-knnfeat). — [LESSONS.md](work/retrieval/LESSONS.md)
- Seed bag (3 seeds): 0.8122, +0.0067 over the seed mean at 60k. — [LESSONS.md](work/retrieval/LESSONS.md)
- Scale:
  - 60k -> 150k: +0.020.
  - 150k warm0, 2 seeds: 0.8256 / 0.8259.
  - XGB on the same split: 0.8333.
  - Best NN + XGB blend: 0.8353.
  - Source: [LOG.md 2026-11-24 13:10 Muse retrieval](LOG.md); [PATHS.md row "retrieval"](PATHS.md)
- Killed without running: the k / tau / mode sweeps, the BPR ablation, PCA whitening.
  — [work/retrieval/LESSONS.md](work/retrieval/LESSONS.md)
- Cost $0 (CPU). Verdict: COMPLETE / closed, sandbox only, never in the merge pool. — [PATHS.md](PATHS.md)

**Stage 1: merge-2 TabR (24 Nov 18:25), Muse it22 warm0 recipe on the merge folds**
- Setup:
  - k=50; bank = a random half of the fit rows; quantile-CDF inputs; 2 seeds; fixed epoch 5 of a 6-epoch cosine
    schedule.
  - Source: [LOG.md 2026-11-24 18:25](LOG.md)
- 2-seed bag by fold:

  | K1 | V1 | K3 | V2 | 4-fold mean |
  |---|---|---|---|---|
  | 0.83454 | 0.83530 | 0.83686 | **0.83695** | 0.83592 |

  — [LOG.md 2026-11-24 18:25](LOG.md)
- Caruana 7-leg: tabr weight 0. Honest holdout H2 7-leg 0.84126 vs base4 0.84139. — [LOG.md 2026-11-24 18:25](LOG.md)
- Cost: ~$1.3 for DCN + TabR together. TabR took 12-22 min per fold of ~72 min total.
  — [LOG.md 2026-11-24 18:25](LOG.md)
- Verdict: NOT adopted. It still sits in legs.json as `tabr`; it has a test csv. — [work/merge/legs.json](work/merge/legs.json)

**Stage 2: tabr CPU sandbox (24 Nov 18:15-23:00)**
- Setup: 2 local folds at the merge cut points, fit = 150k rows, valid = next 60k, seed 0, last epoch.
  — [LOG.md 2026-11-25 00:40](LOG.md); [work/tabr/results/A*.json](work/tabr/results/)
- Results:

  | arm | change | K3 / V2 / mean | delta |
  |---|---|---|---|
  | A0 | Muse recipe | 0.82968 / 0.82718 / 0.82843 | reference |
  | A1 | + self-match exclusion | mean 0.82837 | -0.00006 |
  | A2 | + bank = all fit rows, 50% sampled per batch | mean 0.82938 | +0.00101 (1 of 2 folds) |
  | A3 | + TabM PLE (32 bins, d 8) | mean 0.83049 | +0.00111 vs A2; +0.00206 vs A0 (2 of 2) |
  | A4 | paper TabR arch (W_K, -L2, W_Y(y)+T(k-k_i), m 96) | mean 0.82877 | -0.00172 |
  | A5 | paper arch, lr 3e-4 + bank refresh | K3 0.82988, V2 OOM | -0.0029 |
  | A6 | + TabM raw embeddings + 16 cats | mean 0.82814 | -0.00235 (overfits) |

  — [LOG.md 2026-11-25 00:40](LOG.md)
- A3 seeds 0/1 differ by <= 0.0005; the 2-seed bag adds +0.0012 on both folds; seed corr 0.97.
  — [LOG.md 2026-11-25 00:40](LOG.md)
- Crashed or stalled on memory, never rerun: A7 (paper arch N_E=1), A8 (refresh), A9 (causal context), A10 (k 96).
  — [LOG.md 2026-11-25 00:40](LOG.md); [DREAM_PASS.md §2](work/tabr/DREAM_PASS.md)

**Stage 3: GPU screen + tabr2 (24 Nov 23:39 - 25 Nov 02:03)**
- A3 recipe on K3 + V2, 2 seeds, epoch 5:

  | | V2 seed 0 | V2 seed 1 | V2 2-seed bag | K3 2-seed bag |
  |---|---|---|---|---|
  | **tabr2** | 0.83835 | 0.83913 | **0.83932** (+0.00237) | 0.83904 (+0.00218) |

  — [LOG.md 2026-11-25 00:40](LOG.md)
- Logit corr rose with the fixes:

  | vs leg | merge-2 tabr | tabr2 |
  |---|---|---|
  | nn | 0.9715 | 0.9816 |
  | tf | 0.9771 | 0.9864 |
  | xgb | 0.9742 | 0.9799 |

  — [LOG.md 2026-11-25 00:40](LOG.md)
- Blend gates:
  - H2 gate: base4 + tabr2 0.84138 vs 0.84139 (-0.00001), w 0.02 -> FAIL.
  - V2-half gate: 0.84154 = 0.84154, w 0.
  - Source: [LOG.md 2026-11-25 00:40](LOG.md); [DREAM_PASS.md §1](work/tabr/DREAM_PASS.md)
- Cost: screen ~$0.9; FULL fit ~$1.
  - Test seed corr 0.99.
  - Test bank = all train rows, float64 search.
  - Source: [DREAM_PASS.md §7](work/tabr/DREAM_PASS.md); [legs.json "tabr2"](work/merge/legs.json)
- tabr2 is one of the 19 legs in the public-best equal mean (0.83529).
  - Test spearman vs xgb: 0.987.
  - "Our 4 + TabR + RealMLP on top of Arsen-only add only +0.00003" on public.
  - Source: [LOG.md 2026-11-25 04:45](LOG.md)

**Stage 4: free analyses (25 Nov 02:30)**
- Segment analysis: tabr2 - nn = -0.0004..-0.0057 in nearly every segment.
  - Exception: authors unseen in the fit window (5% of rows): 0.8069 vs 0.8056; a 10% mix gains +0.00018 there.
  - Source: [DREAM_PASS.md §3](work/tabr/DREAM_PASS.md); [results/analysis_v2.json](work/tabr/results/analysis_v2.json)
- Disagreement d = logit(tabr2) - logit(base4): std 0.42, corr with the base4 residual -0.0012, i.e. noise.
  — [DREAM_PASS.md §3](work/tabr/DREAM_PASS.md)
- Neighbour diagnostic, top-50 neighbours, train vs valid queries:

  | | same user | same author | label mean (pos query) | future neighbours | median gap |
  |---|---|---|---|---|---|
  | train queries | 0.03% | 29.9% | 0.139 | 49% | 15.5 h |
  | valid queries | 0.00% | 30.4% | 0.157 | 0% | 34.6 h |

  — [DREAM_PASS.md §6](work/tabr/DREAM_PASS.md)

**Stage 5: reopen arms (25 Nov 05:00-10:05)**
- Setup: V2 only, 2 seeds, epoch 5, ~$6.9 total. Blend check = Caruana picked on V2 half 1 and scored on half 2,
  base4 = 0.841536, pool = 0.842015. — [LOG.md 2026-11-25 10:15](LOG.md); [results/v2arm_check.json](work/tabr/results/v2arm_check.json)
- Results:

  | arm | change | solo V2 (seeds) | d vs B0 | base4 + arm d (w) | pool + arm d (w) |
  |---|---|---|---|---|---|
  | B0_ctrl | none; = A3 exactly | 0.83932 | 0 | 0 (0) | 0 (0) |
  | B1_resid | XGB offset + residual retrieval, zero-init head | 0.83571 (both seeds) | -0.00361 | -0.000063 (.11) | -0.000061 (.08) |
  | B1b_resid_init | B1, normal-init head | 0.83571 | -0.00361 | -0.000063 (.11) | -0.000060 (.08) |
  | B2_past | past-only train context, gap ~U(0, 24 h) + gap embedding | 0.83941 (.83886 / .83900) | +0.00009 | +0.000002 (.02) | 0 (0) |
  | B3_cf | + user / video CF contexts (emb PCA-32, top-32) | 0.83938 (.83865 / .83905) | +0.00006 | 0 (0) | 0 (0) |
  | B4_keyf | key built from the top-200 XGB-gain features | 0.83921 (.83858 / .83875) | -0.00011 | 0 (0) | 0 (0) |
  | **C23_past_cf** | B2 + B3 | **0.83959** (.83911 / .83905) | +0.00027 | +0.000007 (.04) | 0 (0) |

- B1 collapsed to the XGB offset:
  - Learned correction std 0.0002.
  - Head weight 0.13 -> 0.03.
  - Train loss flat at 0.2707.
  - Yet a 2-input logistic of offset + A3 gives 0.83998 vs 0.83502, so the signal exists. Cause not found.
  - Source: [LOG.md 2026-11-25 10:15](LOG.md)
- No full fit of C23. Its preds are in out/registry/tabr_c23. — [LOG.md 2026-11-25 10:15](LOG.md)

**Stage 6: research round 3 + probes (25 Nov 11:00-16:05, $0)**
- P1, the entity-recurrence claim "0.5-0.7% seen" was WRONG and was corrected.
  - By ID: item 89%, author 95%, user 5.6% of V2 rows were seen in the fit window.
  - Video neighbours are 81% same-item rows.
  - Source: [LOG.md 2026-11-25 16:05](LOG.md); [DREAM_PASS.md §10](work/tabr/DREAM_PASS.md)
- P2, post-blend kNN residual correction: -0.00003..-0.00128 on h2 in all 12 settings. — [LOG.md 2026-11-25 11:00](LOG.md)
- n2 label-aware probe, increment over ctrl XGB / N1 / pool:

  | signal | ctrl XGB | N1 | pool |
  |---|---|---|---|
  | content TE | +0.00000 | +0.00000 | +0.00000 |
  | affinity | +0.00002 | +0.00005 | +0.00006 |
  | deviation (own minus neighbour mean) | -0.00006..+0.00001 | | |

  — [LOG.md 2026-11-25 15:20](LOG.md)
- n3 probe, all V2 rows, increment over ctrl XGB / N1 / pool:

  | signal | ctrl XGB | N1 | pool |
  |---|---|---|---|
  | item / author TE | -0.00007 | -0.00006 | -0.00006 |
  | trend | -0.00014 | -0.00011 | -0.00016 |
  | affinity | -0.00002 | -0.00003 | -0.00002 |
  | all | -0.00028 | -0.00024 | -0.00027 |

  — [LOG.md 2026-11-25 16:05](LOG.md)
- N4 (target decomposition): N/A, because train has no second label. — [LOG.md 2026-11-25 11:00](LOG.md)

**Stage 7: N1 (25 Nov 12:20-15:20). XGB leg with label-free neighbour aggregates; not a TabR NN.**
- Setup: user / video emb PCA32 cosine spaces, k 10 / 100, excluding +-4 h, 124 columns. — [LOG.md 2026-11-25 12:20](LOG.md)
- N1 results:

  | arm | V2 solo | pool d (w) | base4 d (w) | 22-leg equal mean d | cost |
  |---|---|---|---|---|---|
  | control (= xgb) | 0.84100 | | | | |
  | N1 original | 0.84073 (-0.00027) | +0.000067 (.19) | +0.000098 (.30) | +0.000035 | ~$0.5 |
  | gate | 0.84090 | +0.000018 | +0.000045 | +0.000028 | ~$0.4 for all 3 fixes |
  | prune | 0.84075 | +0.000011 | +0.000090 | +0.000027 | |
  | gate_prune | 0.84097 | +0.000025 | +0.000057 | +0.000025 | |

  — [LOG.md 2026-11-25 12:20](LOG.md); [LOG.md 2026-11-25 15:20](LOG.md)
- No N1 test preds and no saved booster for the original arm; a full fit needs Siddhant's OK.
  — [LOG.md 2026-11-25 12:20](LOG.md); [DREAM_PASS.md §10](work/tabr/DREAM_PASS.md)

### Inferences
- Every TabR NN context / architecture variant except B1 lands within +-0.0003 of tabr2 solo, with logit corr
  0.994-0.998 to tabr2.
  - Source of the corr range: [v2arm_check.json](work/tabr/results/v2arm_check.json).
  - The architecture/context levers tried move the leg less than one extra seed would. The tabr2 seed spread is
    0.0008 on V2.
- TabR path spend so far, roughly:
  - merge-2 share ~$1;
  - screen $0.9;
  - full fit $1;
  - reopen $6.9;
  - N1 + fixes $0.9.
  - Total ~$10-11. The pass #13 ledger said ~$7.8 before N1.

### Gaps
- Muse's 150k warm0 numbers (0.8256 / 0.8259) are in LOG / PATHS but not in the local results_hp.jsonl. They are
  stated as "main-chat/HP reports".
- The exact per-arm GPU cost split of the $6.9 reopen spend is not logged. Only "CF arms 2x time per seed" is.

## Q2. Which hypotheses were refuted with numbers?

### Takeaway
The hive refuted every mechanism by which a same-input retrieval NN could add blend value here, each with a number:

| refuted hypothesis | measurement |
|---|---|
| defect fixes raise blend value | solo +0.0024, blend -0.00001 |
| self-match leak matters | -0.00006 |
| training context is too easy | same-user 0.03% vs 0.00% |
| residual retrieval works | collapses to the offset, -0.00361 |
| new context views add | B2 / B3 / C23, weight 0 in the pool |
| entity memory / trend / local structure add forward in time | all <= 0 |
| paper-faithful TabR helps | -0.0017..-0.0029 |

### Cited Findings
- "Fixing defects raises blend value": refuted.
  - tabr2 solo +0.00237 on V2, H2 gate -0.00001, weight 0.02.
  - Corr with nn 0.9715 -> 0.9816.
  - Source: [LOG.md 2026-11-25 00:40](LOG.md); [LESSONS.md](LESSONS.md)
- "Self-match leak is the big bug": refuted, A1 -0.00006.
  - Muse's L2-normalised 64-d keys + MHA give near-uniform attention.
  - Source: [LOG.md 2026-11-25 00:40](LOG.md); [DREAM_PASS.md §4](work/tabr/DREAM_PASS.md)
- "Paper-faithful similarity (TabR Table 2's biggest ablation) helps here": refuted. A4 -0.00172; A5 -0.0029 on K3.
  — [LOG.md 2026-11-25 00:40](LOG.md)
- "TabM inputs (raw embeddings + cats) help retrieval": refuted. A6 -0.00235 (0 of 2 folds); it overfits.
  — [LOG.md 2026-11-25 00:40](LOG.md)
- "Training context is easier than eval context (same user / near-duplicates)": refuted.
  - Same-user share 0.03% vs 0.00%; same-author 29.9% vs 30.4%.
  - Positive-query neighbour label mean 0.139 vs 0.157.
  - Source: [DREAM_PASS.md §6](work/tabr/DREAM_PASS.md)
- "Time mismatch in training context costs blend value": the mismatch is real (49% future neighbours), but fixing it
  (B2_past) gave solo +0.00009 and pool weight 0. — [LOG.md 2026-11-25 10:15](LOG.md)
- "Residual retrieval on an XGB offset decorrelates": refuted as implemented.
  - The NN learns nothing (correction std 0.0002); solo 0.83571.
  - Pool -0.00006 at weight .08.
  - Source: [LOG.md 2026-11-25 10:15](LOG.md); [LESSONS.md](LESSONS.md)
- "A CF / embedding-cosine second context adds new information": B3 solo +0.00006, weight 0. — [LOG.md 2026-11-25 10:15](LOG.md)
- "Key-only feature selection helps": B4 -0.00011. — [LOG.md 2026-11-25 10:15](LOG.md)
- "Solo gain on a zero-weight leg becomes blend gain": refuted, C23 +0.00027 solo -> pool weight 0.
  — [LESSONS.md](LESSONS.md) (pass #13)
- Kernel-regression channels, all measured forward in time:

  | channel | measured | source |
  |---|---|---|
  | entity memory: item / author TE | -0.00007 | n3 |
  | entity memory: video-kNN TE | +0.00000 | n2 |
  | local structure: kNN of blend residuals | -0.00003..-0.00128 | P2 |
  | non-stationarity: trend / momentum | -0.00014 | n3 |

  — [DREAM_PASS.md §10](work/tabr/DREAM_PASS.md)
- Within-window kNN gains are near-duplicate leakage: half-1 leave-one-out +0.00083 vanished on half 2.
  — [RESEARCH_NOVEL.md §2](work/tabr/RESEARCH_NOVEL.md)
- Muse sandbox: the retrieval head's value over its own encoder is about 0 (frozen 0.7917 vs warm MLP 0.8079; 240k
  head 0.8142 < warm MLP 0.8168). — [work/retrieval/LESSONS.md](work/retrieval/LESSONS.md)
- "Lower correlation = blend value": refuted for retrieval (merge-2 tabr corr 0.97, weight 0) and elsewhere (ODST
  0.976, weight 0). — [LOG.md 2026-11-24 18:25](LOG.md); [LOG.md 2026-11-25 11:30 pass #14](LOG.md)
- "Video / user entities are ~99% new at test": refuted by the hive itself, which retracted its own P1. By ID, 89% of
  V2 items and 95% of authors were seen. — [LOG.md 2026-11-25 16:05](LOG.md)

### Inferences
- The surviving theory ([DREAM_PASS.md §10](work/tabr/DREAM_PASS.md)):
  - learned-metric collapse (corr 0.98-0.996);
  - rare-positive SNR: ~2.5 positives in k=50, which drives near-uniform attention.
- Both predict that same-input TabR NNs stay near-copies whatever the knob. Neither has been tested by an
  intervention that targets it directly; see Q3 (temperature / k / class-split banks).
- The P1 correction weakens one plank of RESEARCH_NOVEL §3 ("retrieval can only generalise by similarity because
  test entities are new"). Entities do recur (89% items). The n2 / n3 probes then showed the exact-entity label
  channel adds <= 0 over XGB anyway, so the conclusion survived for different reasons.

### Gaps
- B1's failure cause was never found: the "signal exists, optimisation collapses" case was left open.
  - A stop-gradient on the offset, a larger head lr, or training on residual targets directly (no additive offset)
    were not tried.
  - Source: [LOG.md 2026-11-25 10:15](LOG.md)
- The memory-crashed sandbox arms (A7 paper arch N_E=1, A8 refresh, A9 causal context, A10 k 96) have no numbers.

## Q3. Levers never tested (gap analysis)

### Takeaway
On the full V2 data the TabR NN was only ever run with:

| setting | value |
|---|---|
| k | 50 |
| emb_dim / hidden | 64 / 256 |
| epochs | 6, cosine, fixed epoch 5 |
| loss | BCE + 0.3 x BPR |
| lr / wd | 1e-3 / 1e-4 |
| dropout | 0.1 |
| batch | 512 |
| seeds | 2 |
| inputs | the 795-col PLE surface |

Most hyperparameter levers were tested only in Muse's 60k sandbox, or not at all. Several are untested at full scale.
The history (Q1 / Q2) says none is likely to buy blend weight unless it changes the information the model sees.

### Cited Findings (what the fixed recipe is; what was and was not tried)
- tabr2 config:
  - enc ple (32 bins, d_ple 8), Muse arch;
  - self_excl, bank_frac 1.0, cand_frac 0.5;
  - epochs 6, batch 512, lr 1e-3, wd 1e-4, bpr 0.3, dropout 0.1;
  - k 50, emb_dim 64, hidden 256, cosine schedule.
  - Source: [work/tabr/tabr_modal.py CFG line 32-34](work/tabr/tabr_modal.py)
- Loss function: BPR 0.3 + BCE in every run.
  - The BPR ablation was "killed without running" in Muse's sandbox. No focal or pure-BCE TabR run exists.
  - Adjacent evidence: TabM ranking main loss -0.0008 (#56); HCT-ODST hinge vs BCE +0.00013 / -0.00019 (no effect).
  - Source: [work/retrieval/LESSONS.md](work/retrieval/LESSONS.md); [LOG.md 2026-11-25 10:50](LOG.md)
- k: 50 in every full-scale run.
  - k 200 only in Muse it4, confounded with ID embeddings.
  - A10 (k 96) crashed.
  - The Muse k / tau sweeps were killed.
  - Source: [results.jsonl](work/retrieval/results.jsonl); [LOG.md 2026-11-25 00:40](LOG.md); [work/retrieval/LESSONS.md](work/retrieval/LESSONS.md)
- Attention temperature / sharpening: never tested.
  - It is RESEARCH_DEEP item 7 ("learnable inverse temperature initialised high; L2-logit label vote; ModernNCA
    soft-NN aux").
  - The diagnosis "near-uniform attention" is stated, but no intervention ran.
  - Source: [RESEARCH_DEEP.md](work/tabr/RESEARCH_DEEP.md)
- Epochs / longer training:
  - Muse 60k: 4 / 6 / 8 all worse than 6.
  - Full scale: only 6 epochs, but ep3 / ep4 / ep5 preds exist.
  - This note's free check (below): ep3 0.83929, ep4 0.83914, ep5 0.83932, snapshot 3+4+5 0.83938.
  - Source: [work/retrieval/LESSONS.md](work/retrieval/LESSONS.md); [results/eqmean_check.json](work/tabr/results/eqmean_check.json)
- Larger d: emb 128 / 256 and hidden 512 were tested only at 60k (all negative or noise). Never at full scale.
  — [work/retrieval/LESSONS.md](work/retrieval/LESSONS.md)
- Seeds:
  - Full-scale TabR has only ever had 2 seeds.
  - V2 bag over seeds: 0.83932 vs seed mean 0.83874 (+0.00058).
  - The analogous TabM M=4 check gave solo +0.00041 and Caruana +0.00002.
  - Source: [LOG.md 2026-11-25 00:40](LOG.md); [LOG.md 2026-11-24 18:25](LOG.md)
- Distillation: never tried. research/retrieval-legality.md lists it only as a legality fallback.
  — [research/retrieval-legality.md](research/retrieval-legality.md)
- Input feature sets:

  | input change | arm | result |
  |---|---|---|
  | raw embeddings + cats | A6 | -0.00235 |
  | key from top-200 features | B4 | -0.00011 |
  | Arsen's feature set as TabR inputs | none | never |
  | sid ID TE / count blocks in TabR | none | never |
  | N1 neighbour aggregates into TabR or any NN | none | never |

  - Adjacent evidence: RealMLP + 39 ID encodings: solo 0, blend +0.00003.
  - Source: [LOG.md 2026-11-25 00:40 / 10:15 / 03:08](LOG.md); [DREAM_PASS.md §9 item 5](work/tabr/DREAM_PASS.md)
- TabM-style ensembling (BatchEnsemble heads) inside TabR: never.
  - Deprioritised as "pulls toward TabM: low blend value".
  - Source: [RESEARCH_DEEP.md item 10](work/tabr/RESEARCH_DEEP.md)
- Recency weighting of training rows: never in TabR. The drift path found recency weights inconclusive for the
  XGB proxy. — [LOG.md 2026-11-24 23:30](LOG.md)
- Test-time bank:
  - V2 preds use bank = fit rows [0, 1.15M).
  - The tabr2 FULL fit already uses bank = all train rows (incl. the V2 rows) for test.
  - Never tested: the V2-trained model scored on test with the full-train bank (no retrain). It cannot be validated
    on V2 without leakage.
  - Source: [legs.json "tabr2"](work/merge/legs.json); [RESEARCH_DEEP.md item 14](work/tabr/RESEARCH_DEEP.md)
- ModernNCA as the head on the full data: never. Only Muse's 60k it1 (0.7704, before crosses / TabR mode).
  — [work/retrieval/README.md](work/retrieval/README.md); [RESEARCH_DEEP.md item 9](work/tabr/RESEARCH_DEEP.md)
- Untested proposals: N2 class-split likelihood-ratio retrieval; N3 RAT cross-sample token attention.
  — [RESEARCH_NOVEL.md §4](work/tabr/RESEARCH_NOVEL.md)
- Periodic time embedding: dropped untested, because hour of day is already feature3. — [DREAM_PASS.md §6](work/tabr/DREAM_PASS.md)
- N1 follow-ups never run ([DREAM_PASS.md §9](work/tabr/DREAM_PASS.md)):
  - lag-matched past-only neighbours for fit rows (N1b);
  - similarity-weighted aggregates;
  - new spaces (joint user x video, the frozen tabr2 key);
  - N1 columns into an NN leg;
  - N1 full fit + saved booster.
- C23 full fit: never; there are no C23 test preds. — [LOG.md 2026-11-25 10:15](LOG.md)

### Inferences
- The levers in the user's list, sorted against the history:

  | lever | status | why that status |
  |---|---|---|
  | loss | untested at any scale for TabR | |
  | temperature | untested | |
  | k at full scale | untested | |
  | distillation | untested | |
  | TabM-ens inside TabR | untested | |
  | recency weighting | untested | |
  | Arsen features as inputs | untested | |
  | seeds > 2 | untested | |
  | epochs | effectively closed | ep3/4/5 within 0.0002, snapshot +0.00006 solo, -0.000004 blend |
  | larger d | closed at 60k only | |
  | test bank incl. V2 rows | already in the tabr2 full fit | |

- Mechanism. Of the untested levers, only those that change the information or function class can plausibly escape
  the corr 0.98-0.996 collapse:
  - class-split banks (N2);
  - neighbour aggregates or ID encodings as TabR inputs;
  - Arsen's features.
  - Temperature, k, loss, d, seeds and epochs are solo-AUC knobs. Pass #13 and LESSONS record 4+ instances where
    solo gains on zero-weight legs did not convert.
- Under equal weighting (see Q4) a TabR leg's solo gap to the pool average matters directly. Raising solo by
  +0.001 or more is the only route to a positive equal-weight contribution for a NN leg at corr 0.99. That favours
  more seeds, temperature and Arsen inputs over decorrelation tricks.
- This is an inference, not measured.

### Gaps
- No measurement exists for any lever marked "never". Expected sizes in RESEARCH_DEEP are agent estimates marked
  [est], not results.

## Q4. CPU measurement: each TabR-family pred inside an EQUAL-WEIGHT probability mean

### Takeaway
In an equal-weight probability mean, every TabR NN pred is a small net NEGATIVE:
- Removing tabr2 from the 19-model public-best composition gains +0.000032 on V2 (7 of 8 time blocks).
- Removing both TabR legs from the 22-leg legs.json pool gains +0.000082 (8 of 8 blocks).
- Adding any reopen arm (B2 / B3 / B4 / C23) loses -0.000016..-0.000045, with 0-2 of 8 blocks positive.
- Only the N1 XGB variants add: +0.000017..+0.000035, 5-7 of 8 blocks.
- The best actionable swap, 19-model pool - tabr2 + N1: +0.000058 all V2 / +0.000044 h2.
- Every one of these effects is below the ~+-0.0001 single-run noise the LOG cites.

### Cited Findings
**Method.** [work/tabr/eqmean_check.py](work/tabr/eqmean_check.py) (sha256 35faf83eff64…), output
[work/tabr/results/eqmean_check.json](work/tabr/results/eqmean_check.json) (sha256 84fa43b620e6…). CPU, ~75 s.
- Leg loading copies `v2arm_check.leg`: multi-file leg = weighted logit mean -> sigmoid.
- Pool = plain mean of probabilities.
- TabR arms = logit mean of s*_ep5_va.npy -> sigmoid.
- N1 arms = out/tabr/n1/V2/*_va.npy.
- AUC = sklearn roc_auc_score on out/sid/y.npy rows [1.15M, N) and h2 [1,343,819, N).
- "blocks+" = number of 8 contiguous V2 time blocks where the delta is > 0.

**Sanity checks.**
- The sub19 pool (ours 4 + Arsen v2 5 + Arsen v1 8 + tabr2 + realmlp v2_r2_ep24, as in work/merge/build_subs.py)
  scores 0.841745 on V2. The LOG reports 0.84174 for 1_all_eq.csv (public 0.83529).
- N1 add on legs22 = +0.000035, matching the LOG's "+0.000035".
- The N1 ctrl pred equals the xgb leg (max |diff| 1e-16).
- Sources: [LOG.md 2026-11-25 04:45](LOG.md); [LOG.md 2026-11-25 15:20](LOG.md)

**Pools.**
- legs22 = all 22 legs.json legs with V2 preds (incl. merge-2 `tabr`, `tabr2`, the diagnostic `tf_lr6` that has no
  test preds, and `dcn` loaded as 3 files: bag + s0 + s1). V2 0.841607, h2 0.841844.
- sub19 = the public-best composition. V2 0.841745, h2 0.841981.

**Solo V2 AUC (all / h2).**

| pred | all V2 | h2 |
|---|---|---|
| merge-2 tabr | 0.83695 | 0.83756 |
| tabr2 (A3) | 0.83932 | 0.83968 |
| B1 / B1b | 0.83571 | 0.83502 |
| B2_past | 0.83941 | 0.83975 |
| B3_cf | 0.83938 | 0.83983 |
| B4_keyf | 0.83921 | 0.83961 |
| C23_past_cf | 0.83959 | 0.83995 |
| N1 | 0.84073 | 0.84077 |
| N1 gate | 0.84090 | 0.84093 |
| N1 prune | 0.84075 | 0.84095 |
| N1 gate_prune | 0.84097 | 0.84110 |
| ref: xgb | 0.84100 | 0.84111 |
| ref: nn | 0.84034 | 0.84065 |

**Removal deltas** (pool without the leg minus pool):

| removed | legs22 d_all / d_h2 / blocks+ | sub19 d_all / d_h2 / blocks+ |
|---|---|---|
| tabr2 | +0.000020 / +0.000011 / 6 | +0.000032 / +0.000022 / 7 |
| merge-2 tabr | +0.000058 / +0.000045 / 7 | not in pool |
| tabr2 + tabr | +0.000082 / +0.000061 / 8 | n/a |

**Add as one more equal leg** (logit corr with pool logit in brackets):

| added | legs22 d_all / d_h2 / blocks+ | sub19 d_all / d_h2 / blocks+ |
|---|---|---|
| A3 = tabr2 again (B0 identical) [0.987] | -0.000026 / -0.000017 / 1 | -0.000038 / -0.000031 / 0 |
| B1_resid (B1b identical) [0.982] | +0.000020 / -0.000028 / 5 | +0.000015 / -0.000041 / 5 |
| B2_past [0.988] | -0.000022 / -0.000016 / 2 | -0.000033 / -0.000027 / 1 |
| B3_cf [0.990] | -0.000024 / -0.000015 / 2 | -0.000036 / -0.000026 / 0 |
| B4_keyf [0.987] | -0.000032 / -0.000021 / 1 | -0.000045 / -0.000035 / 0 |
| C23_past_cf [0.990] | -0.000016 / -0.000012 / 1 | -0.000026 / -0.000023 / 1 |
| N1 original [0.992] | **+0.000035 / +0.000032 / 7** | **+0.000027 / +0.000024 / 7** |
| N1 gate [0.991] | +0.000028 / +0.000021 / 7 | +0.000019 / +0.000010 / 7 |
| N1 prune [0.993] | +0.000027 / +0.000032 / 7 | +0.000019 / +0.000023 / 6 |
| N1 gate_prune [0.991] | +0.000025 / +0.000022 / 7 | +0.000017 / +0.000012 / 5 |

**Swap** (TabR arms replace tabr2; N1 arms replace xgb):

| swap | legs22 d_all / d_h2 / blocks+ | sub19 d_all / d_h2 / blocks+ |
|---|---|---|
| B1_resid -> tabr2 | +0.000038 / -0.000020 / 5 | +0.000045 / -0.000023 / 5 |
| B2_past -> tabr2 | +0.000002 / -0.000001 / 5 | +0.000004 / +0.000001 / 5 |
| B3_cf -> tabr2 | -0.000000 / +0.000001 / 5 | +0.000001 / +0.000002 / 5 |
| B4_keyf -> tabr2 | -0.000008 / -0.000006 / 3 | -0.000008 / -0.000006 / 2 |
| C23_past_cf -> tabr2 | +0.000007 / +0.000002 / 5 | +0.000010 / +0.000005 / 6 |
| N1 -> xgb | +0.000013 / +0.000015 / 5 | +0.000016 / +0.000019 / 5 |
| N1 gate -> xgb | +0.000007 / +0.000004 / 6 | +0.000008 / +0.000006 / 6 |
| N1 prune -> xgb | +0.000005 / +0.000015 / 4 | +0.000007 / +0.000018 / 5 |
| N1 gate_prune -> xgb | +0.000004 / +0.000006 / 6 | +0.000006 / +0.000007 / 7 |

**Combined (computed inline with the same functions, not saved to the JSON).**

| change | d_all | d_h2 |
|---|---|---|
| sub19 - tabr2 + N1 | +0.000058 | +0.000044 |
| legs22 - tabr - tabr2 + N1 | +0.000114 | +0.000091 |

**tabr2 epoch / snapshot, free, from the saved A3 ep3/ep4/ep5 preds, swapped in for tabr2 (saved in the JSON as
`a3_epochs`).**

| variant | solo all V2 | solo h2 | swap for tabr2, both pools |
|---|---|---|---|
| ep3 | 0.83929 | 0.83957 | -0.000007 |
| ep4 | 0.83914 | 0.83939 | -0.000006 |
| ep5 (= tabr2) | 0.83932 | 0.83968 | 0 |
| snapshot 3+4+5 | 0.83938 | 0.83968 | -0.000004 |

### Inferences
- Equal weighting penalises weak legs that are not decorrelated. At corr ~0.99 with the pool and a solo AUC
  ~0.0024 below the pool's AUC (and below most legs: xgb 0.84100, Arsen legs ~0.8406-0.8411), each TabR NN leg drags the mean down slightly. The block counts (0-2 of 8 positive on
  add; 7-8 of 8 positive on removal) show the sign is consistent across time, even though the size (2-8e-5) is
  below the LOG's single-run noise (~1e-4).
- The merge-2 `tabr` leg (0.83695) is the most harmful TabR leg in legs22. It is not in the public-best 19-model
  submission. Its test csv exists; any future "all legs equal" submission that includes it would likely lose about
  0.00006.
- A better TabR solo (C23 0.83959 vs tabr2 0.83932) only makes the swap +0.000007..+0.000010. For a TabR NN to add
  positively under equal weights it would need roughly solo >= pool-average quality, i.e. about 0.8405+.
  - Extrapolated: the add delta rises from about -0.000038 to +0.000027 as solo moves from 0.8393 (A3) to 0.8407
    (N1), but N1 is an XGB with a different corr.
- B1_resid gains on all V2 (+0.00002..0.000045) but loses on h2 (-0.00002..-0.00004). It is essentially an
  in-container XGB d8 (solo 0.83571), so its value is time-unstable and not a TabR effect.
- N1 is the only retrieval-derived pred with a consistent positive equal-weight contribution. It would need a FULL
  fit (test preds; ~$0.5, Siddhant's OK; booster not saved) to be used. The "drop tabr2, add N1" combination is the
  largest TabR-path move available under the equal-weight rule (+0.00004..+0.00006 on V2). It is still inside noise.

### Gaps
- No per-leg noise estimate beyond the 8-block sign count. A bootstrap or seed-variance CI on these 1e-5-scale
  deltas was not computed.
- V2 -> public transfer of 1e-5 deltas is unknown. The LOG shows V2 ranked three public bets correctly within
  0.00005, but not at this resolution.
- The legs22 pool includes `tf_lr6`, which has no test preds. The JSON has the per-pool numbers; the sub19 pool is
  the submittable reference.
