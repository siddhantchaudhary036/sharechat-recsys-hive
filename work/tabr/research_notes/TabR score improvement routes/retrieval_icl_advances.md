# Retrieval-based and in-context-learning tabular DL (2023-2026): what could raise a TabR-style model's AUC on a large, time-split, rare-positive CTR task

Scope note: sources are arXiv HTML/abstract pages, read through a summarising fetch tool (exact numbers quoted as extracted). Our reference point is V2 AUC: TabR 0.8393-0.8396 vs XGB 0.8410 (gap about -0.0015), 1.54M rows, 795 features, ~5% positives.

## Q1. TabR / ModernNCA successors and fixes for temporal shift (TabReD; Cai & Ye ICML 2025)

### Takeaway
No 2024-2026 retrieval model has been shown to beat GBDTs on TabReD's binary datasets. On TabReD, retrieval models are the weakest DL family; on HomeCredit (the largest, most CTR-like binary set) XGBoost leads TabR by about 0.017 AUC. Cai & Ye's fixes (zero-lag training data, aligned validation, Fourier time embedding) help retrieval models on average, mostly through the regression sets and Ecom. They **lowered** TabR/ModernNCA AUC on HomeCredit. Our TabR gap to XGB (-0.0015) is already about 10x smaller than the benchmark norm.

### Cited Findings
- TabReD has 8 industrial time-split datasets. The binary ROC-AUC ones are Homesite Insurance (224K rows, 296 features), Ecom Offers (106K, 119) and HomeCredit Default (381K subsampled from 1.5M, 696 features) — [TabReD, Rubachev et al.](https://arxiv.org/html/2406.19380)
- TabReD main table (HomeCredit AUC): XGBoost 0.8670, LightGBM 0.8664, CatBoost 0.8621, MLP-PLR 0.8568, MLP-PLR ens. 0.8585, FT-T 0.8571, ModernNCA 0.8531, TabR 0.8501. Average rank: TabR 6.0 ±2.2, ModernNCA 5.6 ±1.6, MLP-PLR 3.8 ±1.4, MLP-PLR ens. 2.4 ±1.5 (best), XGBoost 2.9 ±1.5 — [TabReD](https://arxiv.org/html/2406.19380)
- TabReD's section heading says retrieval-based models "prove to be less performant on TabReD". Its hypothesis: retrieval assumes training objects help predict test objects, which "can be violated by the presence of gradual temporal shift". Against MLP-PLR, TabR wins only on Delivery ETA and Weather — [TabReD](https://arxiv.org/html/2406.19380)
- Cai & Ye's three protocol principles: (1) minimise training lag, so training data sits close to test time; (2) match the train-val gap to the train-test gap; (3) take validation from the opposite temporal direction. Their "Our Temporal Split" sets the training lag to zero — [Cai & Ye 2025](https://arxiv.org/html/2502.20260)
- Cai & Ye temporal embedding: ψ(t) = [ReLU(Linear(Fourier features over yearly/monthly/weekly/daily periods)), z-scored timestamp trend], plug-and-play. Average gain across TabReD: ModernNCA +0.30%, MLP +1.31%, MLP-PLR +0.01%. A raw timestamp feature hurt (ModernNCA -0.32%); a PLR-encoded timestamp gave ModernNCA +0.02% — [Cai & Ye 2025](https://arxiv.org/html/2502.20260)
- Cai & Ye mean relative improvement over the original TabReD split ("Ours"): TabR +2.20%, ModernNCA +2.49%, TabM +1.25%, XGBoost +2.06%, CatBoost +2.37%. ModernNCA's run-to-run std dropped (-10.8%) under their split, while TabR's still rose (+82.2%) — [Cai & Ye 2025](https://arxiv.org/html/2502.20260)
- Lag ablation: removing training lag helped ModernNCA most (+2.19%) of the three methods tested. The paper attributes this to "the importance of no-lag candidates for retrieval-based methods" — [Cai & Ye 2025](https://arxiv.org/html/2502.20260)
- Per-dataset AUC, original split → "Ours":
  - TabR: Homesite 0.9527→0.9605, Ecom 0.5727→0.6148, **HomeCredit 0.8442→0.8342**
  - ModernNCA: Homesite 0.9571→0.9610, Ecom 0.5712→0.6341, **HomeCredit 0.8487→0.8378**
  - A random split also hurt on HomeCredit: TabR 0.8147, ModernNCA 0.8399
  - TabM (original split) HomeCredit 0.8549 was the best DL number in that table
  
  — [Cai & Ye 2025](https://arxiv.org/html/2502.20260)
- Average rank under their protocol: ModernNCA 4.875, TabM 4.000, TabR 8.125, MLP 8.000 — [Cai & Ye 2025](https://arxiv.org/html/2502.20260)
- ModernNCA vs TabR across 300 datasets: wins 123, ties 108, loses the rest. Training time 87.5 s vs 173.34 s; memory 5.36 GB vs 10.13 GB; average rank 4.56 vs 5.36 — [ModernNCA, Ye et al.](https://arxiv.org/html/2407.03257)
- A 2025 study (seen only as a search summary) reports that ModernNCA "often produces overly smooth predictions, underfitting the data" — [Data uncertainty in tabular DL, arXiv 2509.04430](https://arxiv.org/pdf/2509.04430)
- iLTM (Nov 2025) is a hybrid of tree embeddings, hypernetworks, retrieval and MLPs. Search excerpt only; no TabReD numbers seen — [iLTM](https://arxiv.org/html/2511.15941v1)

### Inferences
- Cai & Ye's average gains come mostly from Ecom and regression; on the HomeCredit-like regime they were negative. Treat "fix the split" as unproven for us. Our V2 protocol already has zero lag between fit and valid.
- The part that transfers is the mechanism "retrieval needs fresh, no-lag candidates". For us that points to keeping the bank as recent as possible at inference, not to changing the training split (see Q6, item 2).
- Our time-gap embedding (+0.0001) is a different mechanism from Cai & Ye's periodic (daily/weekly) Fourier embedding plus trend. A periodic hour-of-day/day-of-week encoding is untested here. Their evidence for ModernNCA is small (+0.30% average relative, regression-heavy).
- Since TabR's variance under temporal split is high (std +82% even under the better protocol), more seeds are likely to matter more for retrieval models than for MLPs.

### Gaps
- No 2025-2026 paper found that proposes a TabR/ModernNCA successor with TabReD wins. The search surfaced only applications and analyses.
- The Cai & Ye MLP HomeCredit "Original" value (0.4730) looks anomalous. It may be an extraction or table error, so it was not used.
- Per-dataset XGBoost/CatBoost numbers under Cai & Ye's protocol were not in the portion read.
- Cai & Ye's TabR/ModernNCA "Original" numbers (HD 0.8442/0.8487) differ from TabReD's (0.8501/0.8531), presumably from different tuning or runs. This was not reconciled.

## Q2. TabM-style parameter-efficient ensembling applied to retrieval models

### Takeaway
No published numbers exist for "MNCA-ens", TabM+retrieval or BatchEnsemble-TabR. The evidence is indirect: plain seed ensembles give consistent gains on TabReD (+0.001 to +0.002 AUC on binary sets), and TabM is the strongest DL model on TabReD and on full-size multi-million-row TabReD data.

### Cited Findings
- TabReD 5-seed ensembles improve over single models on every dataset. MLP-PLR → MLP-PLR ens.: HomeCredit 0.8568→0.8585 (+0.0017), Homesite 0.9621→0.9629 (+0.0008), Ecom 0.5957→0.5981 (+0.0024). MLP HomeCredit 0.8545→0.8557 — [TabReD](https://arxiv.org/html/2406.19380)
- TabM recipe: k=32 (not tuned); non-shared R, S, B adapters, with the first R adapter critical; AdamW, no LR schedule; gradient clipping 1.0; early-stopping patience 16; PLE bins UniformInt[8,32]; lr LogUniform[5e-5, 3e-3] with PLE; weight decay {0, LogUniform[1e-4, 1e-1]}; 15 seeds. Sharing the training batch across submodels (TabM♠) costs "only minor performance loss" — [TabM, Gorishniy et al.](https://arxiv.org/html/2410.24210)
- On full-size TabReD (millions of rows), RMSE: Maps Routing TabM-mini† 0.1583 vs XGBoost 0.1601, MLP 0.1592, TabR OOM. Weather TabM-mini† 1.4090 vs XGBoost 1.4234, FT-T 1.4409, TabR OOM — [TabM](https://arxiv.org/html/2410.24210)
- The TabM paper does not combine TabM-style ensembling with TabR or MNCA. Those appear only as baselines, with MNCA‡ and TabR‡ using periodic embeddings — [TabM](https://arxiv.org/html/2410.24210)
- The TabM authors say attention- and retrieval-based models "struggle, yielding extremely long training times, or being simply inapplicable without additional effort" at large scale — [TabM](https://arxiv.org/html/2410.24210)
- The TabM README (seen via a mirror; self-reported) claims TabM was in the winning solutions of the UM and CIBMTR Kaggle competitions, and reached 25th of 3300+ alone — [TabM repo mirror](https://gitee.com/z21/tabm)

### Inferences
- The cheapest, best-supported "ensembling" change for our TabR is more seeds: 2 → 5, in line with the TabReD/TabR 5-model ensembles. Expected size is about +0.001 solo AUC (by analogy to MLP-PLR on HomeCredit), not verified for retrieval.
- A BatchEnsemble-style TabR is a new mechanism. One option: k adapters on the key MLP and head, sharing the PLE encoder and one top-k retrieval per row. Retrieval cost would be paid once while getting k diverse heads. There is no direct evidence it beats plain seeds. TabM's finding that the first (input-level) R adapter matters most suggests putting adapters before the key encoder, but then each member needs its own retrieval, which multiplies kNN cost.
- Our logit correlation of 0.98-0.996 with XGB/TabM means within-model ensembling mostly raises TabR's solo AUC. It is unlikely to add much to the blend.

### Gaps
- No paper, README or leaderboard found reporting "MNCA-ens" or any TabM×retrieval hybrid with numbers.
- TabM per-dataset TabReD binary results (Homesite/Ecom/HomeCredit) were not in the parts of the TabM paper read. The paper says Table 5 numbers for TabR/FT-T/GBDTs are copied from Rubachev et al.

## Q3. In-context / foundation tabular models with retrieval at >1M rows (TabPFN v2/2.5/3, TabICL/v2, TabDPT, LoCalPFN, Mitra, LimiX)

### Takeaway
As of late 2026, two ICL models claim million-row scale on one GPU: TabPFN-3 (validated to 1M rows × 200 features on one H100, ~107 s fit/predict at 1M rows) and TabICLv2 (million-scale under 50 GB). Neither has published results on CTR-like rare-positive or TabReD data. TabPFN-3's licence forbids commercial or production use. Older retrieval-ICL models (LoCalPFN, TabDPT) are validated only to about 100-130K rows and about 100 features, far below our 1.54M × 795.

### Cited Findings
- **TabPFN-3 (tech report, May 2026)**
  - Validated regimes: 1M rows × 200 features, 100K × 2,000, 1K × 20,000. 53M parameters (classification).
  - Fit and predict at 10^6 training rows each take "~107 s"; GPU and estimator count are not stated. The KV cache is about 7 GiB per estimator at 1M rows. Cached prediction runs at 0.1-3 ms per test point.
  
  — [TabPFN-3 report](https://arxiv.org/html/2605.13986)
- **TabPFN-3: wide tables and large-data results**
  - Above 100K rows, each estimator takes at most 200 features, selected by Gini importance from a light tree model. The estimator count scales up for high-dimensional inputs.
  - On 13 large datasets (100K-1M rows, ≤200 features), it reportedly beats default and 8-hour-tuned XGBoost/CatBoost/LightGBM and TabICLv2 in one forward pass. Only rankings are given, not scores.
  - On four temporal-split regression datasets, it ranked first. No numbers are given. TabReD is not mentioned.
  
  — [TabPFN-3 report](https://arxiv.org/html/2605.13986)
- **TabPFN-3: fine-tuning and licence**
  - No fine-tuning is described for the main classification and regression checkpoints. Distillation into an MLP or tree model is supported.
  - The licence permits research and internal evaluation only. The model, its derivatives and its outputs cannot be used for commercial or production purposes.
  
  — [TabPFN-3 report](https://arxiv.org/html/2605.13986); [HF card](https://huggingface.co/Prior-Labs/tabpfn_3)
- The TabPFN-3 model card says performance is not guaranteed above 1M training samples or >2,000 features. A TabPFN-3.5 successor reportedly accepts up to 1M rows and 20K features, but this comes from a search summary only and was not verified — [HF card](https://huggingface.co/Prior-Labs/tabpfn_3); [Wikipedia](https://en.wikipedia.org/wiki/TabPFN)
- **Test-time compute for TFMs (Oct 2026)**
  - "DiagScale" adapts 0.003-0.03% of parameters, a diagonal query-key similarity update, with gains "comparable to full fine-tuning" across three backbones.
  - Greedy selection over 96 preprocessing configs gave -2.4% error vs default; uniform averaging increased error.
  - Attention-guided retrieval improves TabPFN-3 "on some large tables" and allows source pools beyond the context-memory limit. Context expansion shows "no consistent improvement".
  
  — [Ning et al., arXiv 2610.12005](https://arxiv.org/abs/2610.12005)
- **TabICLv2 (ICML 2026)**
  - "Generalizes effectively to million-scale datasets" under 50 GB GPU memory and is "markedly faster than RealTabPFN-2.5".
  - Without tuning, it surpasses RealTabPFN-2.5 on TabArena/TALENT.
  - Code for inference, pretraining and the prior is on GitHub (soda-inria/tabicl). The abstract gives no exact row or feature limits.
  
  — [TabICLv2](https://arxiv.org/abs/2602.11139)
- TabICL v1 (ICML 2025): pretrained up to 60K rows; runs up to 500K rows × 500 features with about 20 GB GPU memory; reportedly beats TabPFNv2 and CatBoost on large datasets in TALENT — [TabICL](https://arxiv.org/html/2502.05564v2)
- TabPFN-2.5: built for ≤50K rows and 2,000 features. In exploratory runs, about 160K rows × 500 features fit on an 80 GB H100 (outside the validated range). Real-TabPFN-2.5 is fine-tuned on 43 real datasets — [TabPFN-2.5](https://arxiv.org/html/2511.08667v1); [HF card](https://huggingface.co/Prior-Labs/tabpfn_2_5)
- **TabDPT**
  - Retrieves the top-K nearest training rows as context per query: context 2048 with 8 ensemble members at inference; context/query length 1024 in training.
  - Swapping retrieval for random subsampling "significantly hurts performance".
  - Maximum 100 features; wider tables are reduced with PCA. No fine-tuning results. The authors state it "does not explicitly model temporal dependencies, distribution shifts".
  - CC18 AUC: TabDPT 0.933, TabPFN v2 0.932, TabR 0.925, XGBoost 0.926.
  
  — [TabDPT](https://arxiv.org/html/2410.18164)
- **LoCalPFN (kNN context + end-to-end fine-tuning)**
  - Context size k = min(10·√N, 1000). Fine-tuning uses AdamW at lr 0.01 on one RTX 6000 Ada.
  - On 48 medium/large datasets, IQM AUC: LoCalPFN 0.968, LightGBM 0.966, XGBoost 0.965, CatBoost 0.961, TabPFN 0.927.
  - Larger context helps: mean AUC 0.916 with 20 neighbours vs 0.934 with 1000. The training-free kNN-TabPFN saturates at about 100 neighbours.
  - Largest dataset was 130K rows; at most 100 features.
  
  — [LoCalPFN](https://arxiv.org/html/2406.05207)
- LimiX (16M and 2M variants) and LimiX-2 are reported as strong on TabArena/TALENT, with Mitra-v2 at Elo 1769 in LimiX-2's TabArena table. No million-row results were found for LimiX or Mitra (search summaries only) — [LimiX](https://arxiv.org/abs/2509.03505); [LimiX-2](https://huggingface.co/stableai-org/LimiX-2); [LimiX-2M](https://arxiv.org/abs/2606.04485)

### Inferences
- TabPFN-3 is the only ICL candidate with published validation near our scale. A plausible leg is the most recent ≤1M fit rows (which also follows Cai & Ye's "minimise lag" idea), with TabPFN-3's built-in Gini top-200 feature selection per estimator and several estimators to cover more features. Going by the reported ~107 s fit and 0.1-3 ms per test point, V2 (about 390K rows) scoring per estimator takes roughly 40 s to 20 min, so a few estimators fit in about 2 H100-hours.
- Two blockers. (a) The licence: competition use is not clearly "research/internal evaluation", so this is a Siddhant decision. (b) There is no evidence on 5%-positive CTR data with many precomputed embedding features.
- Row-independence: TabPFN-family test rows attend to the cached training keys and values (KV cache), not to each other. That should satisfy the "no test rows as context" constraint, but it should be verified in the code (batch-invariance check).
- TabICLv2 looks like the more open alternative (code released). Its feature limit at 1M rows is unknown; v1 handled 500 features. Our 795 features would likely need selection.
- Fine-tuning within about 2 GPU-hours: the cheapest evidenced route is DiagScale-style adaptation, a tiny fraction of parameters with near full-fine-tune gains, but it is untested at our scale. LoCalPFN's full fine-tuning was shown only up to 130K rows.
- TabDPT's 100-feature PCA bottleneck makes it a poor fit for 795 features that include 14×32-d embeddings.

### Gaps
- No ICL or foundation-model result was found on TabReD, CTR or recsys logs, or on any rare-positive binary task above 1M rows.
- TabPFN-3's exact per-dataset large-data scores, and the GPU and estimator count behind "~107 s", were not in the part read.
- TabICLv2's max features and rows at its 50 GB budget, and its code licence, are not stated on the abstract page.
- The TabPFN-3.5 specs are unverified (Wikipedia and catalogue only).
- No Mitra large-data results found.

## Q4. Training-recipe evidence for retrieval models (epochs, candidate sampling, k, temperature, loss, regularisation, LR schedule, EMA/SWA)

### Takeaway
Hard numbers exist for only three knobs: candidate sampling (30-50% beats 100%), distance (cosine best for classification) and context size (TabR m=96; larger ICL contexts help). Our setup already matches the first two. k=50 is below TabR's default 96. No retrieval-specific numbers were found for epochs, label smoothing, AUC-surrogate losses, EMA/SWA or LR schedules.

### Cited Findings
- **ModernNCA sampling and distance**
  - Stochastic Neighbor Sampling ratio is searched in [0.05, 0.6]. "Sampling 30%-50% of the training set yields better results for ModernNCA than using the full set."
  - Test-time prediction uses the entire training set with soft weights; there is no fixed k.
  - Distance ablation, average rank: classification Cosine 2.111 vs Euclid 2.593, Squared Euclid 2.630, Dot 3.852; regression Euclid 2.500 vs Cosine 2.529.
  
  — [ModernNCA](https://arxiv.org/html/2407.03257)
- **ModernNCA loss, architecture and training**
  - Loss: classification uses the NCA log-likelihood ("sum of log probability provides better performance"). Average rank 2.074 vs original NCA sum 2.519 vs t-distribution 2.333.
  - Embedding: MLP beats linear (rank 2.333 vs 2.778 on classification), with PLR(lite) numeric encoding.
  - Batch size 1024; Optuna for 100 trials; early stopping on validation. The extracted text says the optimizer is SGD (unverified; treat with caution).
  
  — [ModernNCA](https://arxiv.org/html/2407.03257)
- **TabR context and freezing**
  - Context size m=96 throughout. All training objects are candidates; there is no random candidate subset.
  - "Context freeze" computes contexts once after N epochs and reuses them. On full Weather (3M+ rows), training time fell from 18h09m to 3h15m with RMSE 1.315 → 1.325 (CF-1). Freezing after 1 epoch is "roughly neutral" on some datasets and small losses on others (CA 0.406 → 0.414).
  
  — [TabR](https://arxiv.org/html/2307.14338)
- **TabR candidate rules and value module**
  - Appendix B: retrieval during training should mimic deployment, e.g. past-only for time series. Candidates can be filtered per target.
  - Value-module ablation (Table 8): removing the projection of T(k−k_i) onto the label-embedding direction badly hurts, e.g. CA 0.403 → 0.465, WE 1.747 → 2.003.
  
  — [TabR](https://arxiv.org/html/2307.14338)
- Larger context improves ICL retrieval models: LoCalPFN mean AUC 0.916 (20 neighbours) → 0.934 (1000) on medium/large data. TabDPT uses 2048 neighbours, and a context of 256 "hurts less" than replacing retrieval with random subsampling — [LoCalPFN](https://arxiv.org/html/2406.05207); [TabDPT](https://arxiv.org/html/2410.18164)
- TabM recipe used on TabReD: AdamW, **no LR schedule**, gradient clipping 1.0, patience 16 — [TabM](https://arxiv.org/html/2410.24210)
- TabArena notes ModernNCA and RealMLP are "overrepresented in ensembles" because ensemble construction favours "models overfitting the validation data" — [TabArena](https://arxiv.org/html/2506.16791)

### Inferences
- Our candidate sampling (50%) and L2-normalised (cosine) keys already sit in the evidenced sweet spot. More gain from these knobs is unlikely.
- k=50 is about half TabR's default (96). Both the ICL literature and ModernNCA (soft weighting over all rows) point toward more neighbours not hurting. k ∈ {96, 200} is a cheap test with some, though not CTR-specific, support. If attention spreads too thin, a learned temperature pairs naturally with larger k. The "overly smooth" ModernNCA finding weakly supports sharpening.
- Context freeze is a compute lever, not an AUC lever. It could buy more epochs or seeds per GPU-hour for a small cost (about 0.8% RMSE on Weather).
- Our paper-faithful value module being worse contradicts TabR's ablation. That may be specific to our 64-d L2-normalised keys or the rare-positive label. Revisiting it would need a new mechanism.

### Gaps
- No retrieval-model numbers found for epoch count, cosine vs constant LR, label smoothing, BPR/AUC-surrogate losses, EMA/SWA or weight averaging.
- The TabR appendix with the optimizer, lr, batch size and patience was truncated in the part read.
- ModernNCA's epochs, lr and temperature were not given in the text read.

## Q5. Do retrieval models add more in ensembles with GBDTs than solo?

### Takeaway
Benchmarks support "DL + GBDT ensembles beat any single family". There is no published evidence that retrieval models specifically add more in blends than other DL models. TabArena warns that ModernNCA's ensemble weight is inflated by validation overfitting.

### Cited Findings
- **TabArena on ensembling**
  - After post-hoc ensembling, "neural networks are the strongest single models on average"; the top three are TabM, LightGBM and RealMLP.
  - GBDTs and DL "both contribute to ensembles that strongly outperform individual model families".
  - Top-ranked models do not necessarily get the highest ensemble weights.
  - ModernNCA is "overrepresented in ensembles" because of validation overfitting. TabR was not benchmarked.
  
  — [TabArena](https://arxiv.org/html/2506.16791)
- TabArena caps datasets at 250K training rows. TabPFNv2 was restricted to ≤10K rows and TabICL to ≤100K — [TabArena](https://arxiv.org/html/2506.16791)
- TabReD reports only within-family seed ensembles (MLP, MLP-PLR), not GBDT+DL blends — [TabReD](https://arxiv.org/html/2406.19380)
- TabR's best large-data results are dataset-dependent:
  - It beats tuned XGBoost on Weather (397K rows; RMSE 1.690 vs 1.769) and Covertype (581K; accuracy 0.976 vs 0.971).
  - It loses on the largest dataset, MI (1.2M rows; RMSE 0.750 vs XGB 0.741, MLP-PLR 0.744). These are 5-model ensembles.
  
  — [TabR](https://arxiv.org/html/2307.14338)
- TabM is reported (self-reported) in Kaggle-winning solutions; no retrieval-model Kaggle wins were found — [TabM repo mirror](https://gitee.com/z21/tabm)

### Inferences
- With 0.98-0.996 logit correlation to XGB/TabM, our TabR's blend value will be small regardless. The literature gives no reason to expect retrieval to be a special ensemble contributor. Prioritise TabR changes that raise solo AUC (seeds, k, bank freshness), in line with the hive's "strength over decorrelation" rule.
- The ModernNCA validation-overfitting note suggests checking that TabR's blend weight on V2 is not inflated. For example, fit blend weights on the first half of V2 and check them on the second.
- Retrieval models win where local, neighbourhood-specific structure dominates (Weather, Covertype). At 1.2M rows on a ranking-style dataset (MI), TabR lost. That is closest to our regime.

### Gaps
- No Kaggle write-up found that quantifies a retrieval model's (TabR/ModernNCA) blend contribution next to GBDTs.
- No TabArena ensemble-weight numbers per model were in the text read; they are in figures only.

## Q6. Ranked list of concrete changes (by evidence strength, for our TabR)

### Takeaway
The best-evidenced, cheapest moves are more seeds, a larger k (and possibly temperature), and a fresher bank at inference. A periodic time embedding has weaker support. TabPFN-3/TabICLv2 is a separate, higher-variance leg gated by licence and scale. None has CTR-specific evidence, so expected gains are small (about 0.0003-0.001 solo AUC) and must be verified on V2.

### Cited Findings
1. **More seeds (2 → 5), or a TabM-style shared-retrieval multi-head.** TabReD 5-seed MLP-PLR ensemble: +0.0017 AUC HomeCredit, +0.0008 Homesite, +0.0024 Ecom. TabR's own reported results are 5-model ensembles. TabR's run-to-run variance under temporal shift is high (std +82%) — [TabReD](https://arxiv.org/html/2406.19380); [TabR](https://arxiv.org/html/2307.14338); [Cai & Ye](https://arxiv.org/html/2502.20260)
2. **Freshest possible bank at inference ("online update" without retraining).** No-lag candidates matter most for retrieval (ModernNCA +2.19% in the lag ablation). TabR shows that adding new training rows to the candidate set without retraining helps on Weather (Figure 6 only, "preliminary"). TabR also suggests training on a subset and retrieving from the full data — [Cai & Ye](https://arxiv.org/html/2502.20260); [TabR](https://arxiv.org/html/2307.14338)
3. **Larger context k (50 → 96/200), with a learned or tuned temperature.** TabR default m=96. LoCalPFN: 20 → 1000 neighbours raised mean AUC 0.916 → 0.934. ModernNCA uses soft weights over all rows — [TabR](https://arxiv.org/html/2307.14338); [LoCalPFN](https://arxiv.org/html/2406.05207); [ModernNCA](https://arxiv.org/html/2407.03257)
4. **Periodic Fourier time embedding (hour-of-day/day-of-week) plus trend, added to the query/key input.** ModernNCA +0.30% average on TabReD; a raw timestamp hurts (-0.32%) — [Cai & Ye](https://arxiv.org/html/2502.20260)
5. **Context freeze to buy compute** (more seeds or epochs per GPU-hour). Weather 3M rows: 18h09m → 3h15m at RMSE +0.010 — [TabR](https://arxiv.org/html/2307.14338)
6. **Replacement leg: TabPFN-3 (or TabICLv2) on the most recent ≤1M rows, with built-in top-200 feature selection per estimator.** Claims to beat 8h-tuned GBDTs at 100K-1M rows, with about 107 s fit at 1M. Licence is non-commercial; rare-positive CTR is unvalidated. DiagScale-style light adaptation reportedly matches full fine-tuning — [TabPFN-3](https://arxiv.org/html/2605.13986); [TabICLv2](https://arxiv.org/abs/2602.11139); [2610.12005](https://arxiv.org/abs/2610.12005)
7. **Low priority / not recommended:**
   - Re-splitting training data per Cai & Ye: it hurt retrieval on HomeCredit (TabR 0.8442 → 0.8342) — [Cai & Ye](https://arxiv.org/html/2502.20260)
   - TabDPT: 100-feature PCA cap — [TabDPT](https://arxiv.org/html/2410.18164)
   - LoCalPFN: validated only ≤130K rows and ≤100 features — [LoCalPFN](https://arxiv.org/html/2406.05207)
   - Changing the candidate sampling ratio or distance: already at the evidenced optimum — [ModernNCA](https://arxiv.org/html/2407.03257)

### Inferences
- How to test item 2 on V2 without a refit:
  - Train on [0, 1.0M) with the bank also [0, 1.0M), and score V2.
  - Then score V2 again with the bank extended to [0, 1.15M), with no retraining.
  - If the extended bank helps, the test-time bank should include every train row up to the test start, including V2 rows. That respects "bank = train rows only" and needs no model refit.
  
  The "row-independent" constraint holds because test rows never enter the bank.
- Items 1, 3 and 5 can be done in one Modal GPU job sequence: one change at a time, per the hive's greedy V2 rule. Item 4 overlaps with "time embedding" already on the list. The novel part is periodic Fourier priors rather than a gap or raw time.
- Item 6 needs a human decision on licence before any spend. It is also a new path (a foundation-model leg), not a TabR tweak.
- Realistic ceiling: TabReD/Cai & Ye show retrieval models trail XGB by 0.01-0.02 AUC on HomeCredit-like data, while ours trails by 0.0015. These changes may close part of the gap but are unlikely to overtake XGB solo.

### Gaps
- None of these changes has CTR/recsys-specific published evidence. All expected magnitudes are extrapolations from TabReD, OpenML or ICL benchmarks.
- No numbers for TabR's online-update experiment (Figure 6 only).
- The TabPFN-3 licence's applicability to Kaggle-style competitions was not determined.
