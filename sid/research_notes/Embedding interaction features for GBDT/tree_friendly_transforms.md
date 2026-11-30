# Tree-friendly transforms of dense embeddings for GBDT

Context used for judgement: ~1.5M train rows, ROC-AUC, 7 user + 7 video precomputed 32-d embeddings, XGBoost CV ~0.840. Things we already know from our own runs: the 49 user_i·video_j dots gave +0.0061 and the useful pairs are off-diagonal. PCA gave +0.0001. Hadamard products, self-dots and dot aggregates were neutral or negative. The raw 448 dims add nothing. Only row-local features and OOF train-fit models are allowed. 99% of test users are unseen.

## Q0. Why trees struggle with dense embeddings

### Takeaway
GBDTs split on one axis at a time. They do well when each column means something on its own. In a latent embedding the axes have no fixed meaning, and the signal sits in inner products between vectors. So trees need that geometry handed to them as explicit scalar features, which is why our dot products worked and the raw dims did not.

### Cited Findings
- Grinsztajn et al. (NeurIPS 2022) list three inductive biases. (1) Tree models fit irregular, non-smooth targets. Smoothing the target hurts trees much more than it hurts NNs. (2) GBT accuracy barely changes when up to half the features are removed, so GBTs are robust to uninformative features. (3) GBTs are not rotation invariant. Randomly rotating the features reverses the ranking: NNs end up above tree models. The authors argue the original axes carry meaning (age, weight) that trees exploit — [Grinsztajn et al. 2022](https://ar5iv.labs.arxiv.org/html/2207.08815)
- TabPFN's appendix also notes that "GBDT methods are highly sensitive to rotations" — [Hollmann et al., TabPFN](https://arxiv.org/pdf/2207.01848)
- With dot-product-trained embeddings, the latent dimensions have a degree of freedom: rescaling or rotating them leaves the model's scores unchanged. That makes per-dimension values, and even cosine similarities, arbitrary. For linear MF the result depends on how the regularizer was written — [Steck, Ekanadham, Kallus 2024 (Netflix)](https://arxiv.org/abs/2403.05440). A 2026 response argues the ambiguity disappears if training constrains embeddings to the unit sphere — [Bouhsine 2026](https://arxiv.org/html/2602.19393v1)
- An MLP cannot easily learn a dot product from concatenated embeddings. A tuned dot product "substantially outperforms" learned MLP similarities, and the authors call it "non-trivial to learn a dot product with an MLP" — [Rendle et al., RecSys 2020](https://arxiv.org/abs/2005.09683)
- An embedding-pipeline study (256 pipelines, LR vs GBDT downstream) found two things. Concatenating embeddings with the original columns usually beat replacing the columns. PCA to 50 dims gave mixed results. Only 1 of 256 pipelines clearly beat vanilla GBDT: raw bge-base embeddings, no PCA, concatenated, AUC 0.77 vs ~0.72. The study used only 2 datasets — [arXiv 2603.17737](https://ar5iv.labs.arxiv.org/html/2603.17737)

### Inferences
- A dot product u·v = Σ_k u_k v_k is a sum of 32 products. An axis-aligned tree would need a very large number of splits to approximate it. The rotation-sensitivity result says the raw 448 coordinates are close to the worst possible basis for a tree. This matches our results: raw dims add nothing and dots add +0.0061.
- PCA only rotates and reorders the axes. It does not create the interaction, so PCA per set gave ~+0.0001. Hadamard products give the tree 32 noisy pieces of a sum it cannot add up efficiently, which explains the slightly negative result. The general rule: **trees want the aggregation done for them, as one or a few scalars per interaction.** Pre-summed scalars help. Split-up components do not.
- So the most promising direction is to put *better* scalars in front of the tree: learned, weighted or bilinear scores. More dimensions, whether rotated, PCA'd or Hadamard, are the wrong direction.

### Gaps
- I did not find the exact size of the GBT drop under random rotation (it is only in Grinsztajn Fig. 6, which I could not read).
- I found no primary study that applies these transformations to recsys user/item embeddings fed to a GBDT specifically.

## Q1. Learned bilinear scores (FiBiNET / FwFM / FmFM style) fed to XGBoost

### Takeaway
In the CTR literature, replacing a plain inner product with a field-pair weighted or matrixed product clearly helps *shallow* models: +0.003 to +0.014 AUC on Criteo. Inside deep models the differences shrink to about ±0.0005. For us the closest analogue is a shallow FwFM/FmFM fit *on our fixed embeddings*, used as an OOF feature. It is cheap, it directly generalises the 49 dots that gave our biggest win, and it is the transform with the best evidence. Expect a gain well under +0.0061. Its signal will overlap with any NN leg that sees the same embeddings.

### Cited Findings
- FiBiNET defines three bilinear variants with parameter counts. Field-All: p_ij = v_i·W ⊙ v_j, one k×k W. Field-Each: f·k² parameters. Field-Interaction: one W_ij per pair, n·k² parameters — [Huang et al., FiBiNET, RecSys 2019](https://ar5iv.labs.arxiv.org/html/1905.09433)
- FiBiNET shallow models on Criteo. The FM baseline (plain inner product) scored 0.7923 AUC. Hadamard on both embedding sets scored 0.7989. Bilinear variants scored 0.8021 (Field-All), 0.8037 (Field-Each) and **0.8059 (Field-Interaction)**, i.e. +0.0136 over the inner product. On Avazu: FM 0.7745 vs bilinear 0.7785–0.7804 — [FiBiNET Tables 1, 3, 4](https://ar5iv.labs.arxiv.org/html/1905.09433)
- FiBiNET deep models on Criteo: Hadamard-only 0.8105, Field-All 0.8103, Field-Each 0.8104, Field-Interaction 0.8105. Once an MLP is stacked on top, the choice of interaction function barely matters (≤0.0006) — [FiBiNET Tables 3, 4](https://ar5iv.labs.arxiv.org/html/1905.09433)
- FM² (FmFM) paper, Criteo test AUC: LR 0.7917, FM 0.8075, FwFM 0.8092, FvFM 0.8101, FFM 0.8103, **FmFM 0.8109**, DeepLight (deep) 0.8123. FmFM learns a k×k matrix per field pair: s_ij = v_i^T M_ij v_j — [Sun et al., FM² 2021](https://arxiv.org/pdf/2102.12994)
- FwFM adds one scalar weight r_ij per field pair: s = Σ r_ij ⟨v_i, v_j⟩. Its original paper uses different preprocessing, with a Criteo test AUC of 0.7764 for FwFMs_LW, so its numbers are not comparable with FM² — [Pan et al., FwFM 2018](https://arxiv.org/pdf/1806.03514)
- FiBiNet++ found that the bilinear layer inflates the model. It moved to low-rank interaction with a compression MLP and got 12x–16x fewer non-embedding parameters at equal or better AUC — [Zhang & Zhang, FiBiNet++ 2022](https://arxiv.org/pdf/2209.05016)

### Inferences
- **Important difference from the papers:** in the papers, embeddings and interaction weights are learned *jointly*. Our embeddings are fixed. A bilinear model on fixed vectors is just logistic regression on the outer-product features u_i ⊗ v_j: 1,024 features per pair, 50k over 49 pairs. Expect a smaller gain than the papers' joint-training gains.
- Our model zoo, from cheapest to richest:
  1. **FwFM-on-fixed-embeddings**: logistic regression on our 49 existing dots plus the bias scalars. This is nearly free, but the tree can already combine the 49 dots itself, so expect ~0.
  2. **Diagonal-W (weighted dot)**: s_ij = Σ_k w_ijk u_ik v_jk. This is LR on Hadamard products, collapsed to *one scalar per pair*. It is the right way to use the Hadamard information that hurt as raw columns: 7×7×32 = 1,568 weights.
  3. **Low-rank FmFM**: s_ij = (A_ij^T u_i)·(B_ij^T v_j) with rank r ≈ 4–8, which is ~49·2·32·r ≈ 25k params at r=8. Fit it as one logistic model over Σ_ij s_ij plus linear terms on each vector. It trains in minutes in PyTorch on 1.5M rows, on CPU or a single GPU.
  4. Feed XGBoost: the total s and the top ~10 per-pair s_ij that are useful. Do not feed all 49, since the per-pair dots are already there.
- Fit OOF on the 5 time blocks. Each train row gets the score from a model that never saw its block. The test score comes from a model fit on all train, or the average of the fold models. This is a train-only statistic, so it is within the rules. It generalises to unseen users because it works on embedding values, not IDs.
- **Main risk:** the off-diagonal dot pairs already capture much of the cross-set signal. The bilinear score may mostly duplicate the NN/transformer legs, so the gain may show up in the single XGB but vanish in the blend. Check it against the blend, not only the single model.
- Per the champion rule, add **one** feature family at a time: first the total s, then the per-pair s_ij.

### Gaps
- I found no published result on *fixed* (pretrained) embeddings with a learned bilinear head used as a GBDT feature. The papers' gains (+0.003–0.014 shallow) cannot be carried over to our case directly.
- I did not verify FiBiNET's Field-Interaction parameter efficiency at our scale (49 pairs × 32²) against overfitting. Use low rank and L2 regularisation.

## Q2. NN logit into XGBoost: base_margin vs feature vs blend

### Takeaway
XGBoost supports boosting from an external margin (`base_margin`). It must be given the *logit*, not the probability. Kaggle practice overwhelmingly uses OOF predictions as a *feature* or uses a blend. I found no primary head-to-head study of base_margin vs feature vs blend, so this is an empirical call. Cost is low: one extra XGB run per variant.

### Cited Findings
- The official "boost from prediction" demo uses `output_margin=True` predictions and passes them via `set_base_margin`. The docs warn: "we need the margin value instead of transformed prediction" — [XGBoost docs: boost_from_prediction](https://xgboost.readthedocs.io/en/stable/_sources/python/examples/boost_from_prediction.rst.txt); [Python API](https://xgboost.readthedocs.io/en/release_1.6.0/python/python_api.html)
- When a base_margin is given, `base_score` is ignored. The tutorial describes base_margin as a per-sample bias "for stacking an XGBoost model on top of other models". Since XGBoost 2.0 the intercept is estimated automatically unless set — [XGBoost intercept tutorial](https://xgboost.readthedocs.io/en/stable/tutorials/intercept.html)
- Stacking uses CV OOF predictions for every train row as next-level features. Blending uses a holdout — [vecstack](https://redirect.github.com/vecxoz/vecstack); [Kaggle handbook](https://medium.com/global-maksimum-data-information-technologies/kaggle-handbook-tips-tricks-to-survive-a-kaggle-shake-up-23675beed05e)
- A first-place Kaggle Playground (Feb 2025) solution stacked GBDT and NN OOF outputs as Level-2 features in a 3-level stack — [NVIDIA Grandmaster blog](https://developer.nvidia.com/blog/grandmaster-pro-tip-winning-first-place-in-a-kaggle-competition-with-stacking-using-cuml/)
- Porto Seguro: blending ranked OOF outputs of LightGBM and an NN at ~0.8/0.2 weights improved results, because "the NN adds information LightGBM misses" — [Kaggle Workbook (Packt)](https://packtpub.com/en-ar/product/the-kaggle-workbook-9781804611210/chapter/the-most-renowned-tabular-competition-porto-seguros-safe-driver-prediction-1/section/ensembling-the-results-ch01lvl1sec07)

### Inferences
- **base_margin** makes XGB fit the *residual* of the NN in logit space. The trees then spend all their capacity on what the NN missed. The downside is that the result is additive: if the test-time NN logits are scaled differently from the OOF logits, the error goes straight into the output. Our test NN comes from a full-train fit, while the OOF logits come from fold models trained on 80% of the data, so this scale mismatch is a real risk. Optional check: fit a temperature/offset on OOF.
- **As a feature**, XGB can learn interactions such as "trust the NN less for cold users" and is more robust to monotone scale drift (AUC only cares about rank). This is the default Kaggle choice.
- **Blend** keeps the models independent. It is the most robust under time shift, and the hive already has a Caruana blend.
- Our CV→public gap (−0.0055, per the repo's recent commit) suggests preferring the shift-robust options, feature or blend, over base_margin. Test base_margin only as a single A/B against the champion.
- If a learned bilinear score (Q1) is built, it is effectively a small NN logit. Feature vs base_margin applies to it in the same way.

### Gaps
- I found no published study comparing base_margin / init_score stacking with OOF-feature stacking with blending on the same data. The evidence is docs plus Kaggle practice only.

## Q3. Supervised projections (PLS, logistic directions, LDA/SIR) of each 32-d vector or of products

### Takeaway
Supervised linear reduction such as PLS is well established as a step before boosting in high-dimensional, small-n settings. There is no evidence specific to embeddings + GBDT at our scale. For us a per-vector supervised projection mainly adds a first-order "propensity" score for each user and video vector. It is cheap (seconds to minutes) and plausibly worth one test, but the expected gain is small. On u⊙v it is the same as the diagonal-W bilinear model in Q1, so do it there.

### Cited Findings
- Boulesteix applied boosting inside a PLS dimension-reduction framework for microarray classification. PLS is "known to give good prediction accuracy" there — [Boulesteix, SAGMB](https://www.ibe.med.uni-muenchen.de/organisation/mitarbeiter/020_professuren/boulesteix/pdf/sagmb.pdf)
- A soil-spectroscopy study used PLS reduction followed by GBDT — [core.ac.uk 236376466](https://core.ac.uk/download/236376466.pdf)
- A Wells Fargo review compared supervised linear reduction methods. PLS and least-squares PCA "consistently outperform the others" — [Xu, Vaughan, Chen (arXiv 2109.04244)](https://arxiv.org/pdf/2109.04244)
- "The Surprising Robustness of Partial Least Squares" — [arXiv 2409.05713](https://arxiv.org/pdf/2409.05713)
- GBMAP builds a supervised embedding from boosting weak learners. This is the reverse direction (boosting → features for linear models) — [arXiv 2405.08486](https://arxiv.org/pdf/2405.08486)

### Inferences
- A 1–3 component PLS or logistic direction per 32-d vector gives the tree "how click-prone this user vector looks" as a single scalar. Unsupervised PCA ranks directions by variance, not label relevance, which may be why PCA gave only +0.0001. Fit OOF on time blocks.
- Fold-in variant: train one logistic model with linear terms for all 14 vectors (448 weights) as the first-order part of the Q1 bilinear model. Then a single model yields both first-order and pairwise scores.
- LDA with a binary label gives exactly one direction, close to the logistic direction. SIR adds little for a binary target. I found no SIR+trees evidence.

### Gaps
- I found no source on SIR + trees, and no benchmark of supervised projections of recsys embeddings for GBDT.

## Q4. Whitening / anisotropy correction; cosine vs dot vs whitened dot

### Takeaway
Whitening (centre, decorrelate, rescale; BERT-whitening) improves cosine-based *unsupervised* similarity for anisotropic sentence embeddings. For a supervised downstream model it is just one fixed choice of bilinear W (W = Σ_u^{-1/2} Σ_v^{-1/2}), which a learned W (Q1) contains. Cosine vs dot is not a principled choice for MF-style embeddings (Steck). Give the tree the norms and the cosine/dot and let it pick. Expect whitened dots to be ≈0, though they cost almost nothing to try.

### Cited Findings
- BERT-whitening (Su et al., 2021) is a closed-form transform x̃ = (x − μ) W, with W from the SVD of the covariance, optionally keeping the top β dims. It reaches results competitive with BERT-flow and reduces dimension — [Su et al., arXiv 2103.15316](https://arxiv.org/abs/2103.15316)
- Anisotropy is described as a bottleneck for BERT sentence representations. Ethayarajh (2019) linked context-specificity with rising anisotropy — summarized in [Su et al.](https://ar5iv.labs.arxiv.org/html/2103.15316)
- Caveat: BERT-whitening "fails to preserve the local neighbourhood" of embeddings — [arXiv 2208.11790](https://arxiv.org/pdf/2208.11790)
- Cosine similarity of dot-product-trained embeddings can be arbitrary, depending on regularisation — [Steck et al. 2024](https://arxiv.org/abs/2403.05440)

### Inferences
- If the precomputed embeddings were trained with a dot-product objective, then the *raw* dot is what they were optimised for. The cosine discards norm, which is often a popularity/activity signal. This fits our finding that the dot + bias sums and the raw dots carried the signal.
- Whitening each set *before* the cross dots changes which directions dominate. It may help a little where one or two high-variance dims swamp the dot (anisotropy). Compute the mean and covariance on train only; that is allowed. Cost: 14 × 32×32 matrices, seconds.
- Recommendation: do not spend a champion slot on whitening alone unless Q1 is skipped. Q1's learned W strictly includes it.

### Gaps
- I did not obtain BERT-whitening's numeric STS gains, and found no study of whitening's effect on *supervised* downstream AUC, recsys or otherwise.

## Q5. Rotations and random/oblique projections (rotation forest, SPORF)

### Takeaway
Rotation forest (PCA on random feature subsets, then trees) and SPORF (sparse random oblique projections) beat axis-aligned forests on UCI-style benchmarks. The idea of "adding sparse random projections as extra features to GBT" is only suggested, never evaluated. For embeddings the useful oblique direction is a *bilinear* one (u·v), which random linear projections of one vector cannot create. Low priority.

### Cited Findings
- Rotation Forest (Rodriguez, Kuncheva, Alonso, TPAMI 2006) splits the features into K random subsets, runs PCA on each, keeps all components, and trains trees on the rotated data. It was evaluated on 33 UCI datasets against Bagging, AdaBoost and RF — [Kuncheva PDF](https://lucykuncheva.co.uk/papers/jrlkcatpami06.pdf)
- A follow-up (MCS 2007) found that PCA-extracted features beat NDA and random projections. LogitBoost was the only method statistically tied with Rotation Forest, and it was slightly worse on 20 of 32 datasets — summarized in search of [Kuncheva & Rodríguez 2007](https://unpaywall.org/10.1007%2F978-3-540-72523-7_46)
- SPORF (Tomita et al., JMLR 2020) splits on sparse random linear combinations and "significantly improves accuracy" over existing methods on >100 classification problems. The authors say very sparse random projections "can be incorporated into gradient boosted trees to obtain potentially similar gains" (not evaluated) — [Tomita et al., JMLR 21](https://jmlr.org/papers/v21/18-664.html)

### Inferences
- Random rotations of the full feature set hurt GBT (Grinsztajn). Rotation-forest-style PCA *adds* rotated copies on top of the original features instead of replacing them, which is safer. Our PCA test is essentially this, and it gave +0.0001.
- A linear projection of a single vector cannot express a user×video interaction. Oblique projections of the *concatenated* [u, v] give a tree only sums like a·u + b·v, not products. So the random-projection family is the wrong tool for the main signal here.

### Gaps
- I found no evaluation of SPORF-style projections as extra GBT features.

## Q6. GBDT-friendly embedding compression and benchmarks (DeepGBM, embedding-feature studies, TabArena)

### Takeaway
DeepGBM goes the other way: it distils a GBDT into an NN for online learning. It is not a method for making embeddings tree-friendly, and it is memory-heavy. The benchmark evidence on embeddings fed to GBDTs is thin. It points to concatenating rather than replacing, PCA being mixed, and CatBoost or AutoGluon handling embeddings at least as well as XGBoost. In industry, embeddings usually reach GBDT rankers as *similarity scalars*.

### Cited Findings
- DeepGBM (Ke et al., KDD 2019) combines CatNN, for sparse categoricals, with GBDT2NN, which distils GBDT tree structure into an NN for dense numerics. It targets online prediction and reports beating baselines on several datasets — [Microsoft Research PDF](https://www.microsoft.com/en-us/research/uploads/prod/2019/08/deepgbm_kdd2019__CR_.pdf)
- A later benchmark had to exclude DeepGBM because it ran out of memory on a single consumer GPU — [arXiv 2301.00790](https://arxiv.org/pdf/2301.00790)
- PORTAL fed boosting baselines text embeddings PCA'd to 50 dims. "PORTAL, CARTE, AutoGluon, and CatBoost with embeddings are statistically close, while XGBoost slightly trails" — [arXiv 2410.13516](https://arxiv.org/pdf/2410.13516)
- String-encoding study: the default pipeline used 30 PCA components of the text embedding plus the numeric features, into a gradient boosting classifier — [arXiv 2312.09634](https://arxiv.org/pdf/2312.09634)
- Airbnb (KDD 2018 best ADS paper) turned learned listing/user-type embeddings into *similarity features*, e.g. EmbWishlistSim (similarity between a candidate listing and the user's in-session or wishlist listings), for the search-ranking model. They reported ~20–21% CTR gains in similar-listing tests. I could not confirm that the ranker is a GBDT from the sources fetched — [Airbnb engineering blog](https://medium.com/airbnb-engineering/listing-embeddings-for-similar-listing-recommendations-and-real-time-personalization-in-search-601172f7603e); [Grbovic & Cheng, KDD 2018](https://api.crossref.org/works/10.1145%2F3219819.3219885)

### Inferences
- The industry pattern of embedding → similarity scalar → ranker matches our +0.0061 dot result. The next step up within that pattern is a *learned* similarity (Q1), not more raw coordinates.
- CatBoost doing at least as well as XGB with embedding features (PORTAL) is consistent with the hive's finding that a CatBoost leg helps the blend (repo commit a73decf).

### Gaps
- I did not retrieve TabArena results on embedding features; I found no primary source in this session.
- I did not find the DeepGBM paper's exact AUC tables.
- I found no study measuring Hadamard vs dot vs bilinear features *as GBDT inputs*.

## Priority for our setup (inference, ranked by evidence × cost × fit to the rules)
1. **Low-rank FmFM/FwFM on fixed embeddings + first-order linear terms**, fit OOF on 5 time blocks. Feed the total s, then the top per-pair s_ij, as separate one-change tests. Evidence: FiBiNET/FmFM shallow gains of +0.003–0.014 from joint training; ours will be smaller. Cost: minutes. Rules: OK.
2. **NN/bilinear logit as an OOF feature vs base_margin vs blend.** Feature or blend first, because of the CV→public gap. Feed base_margin the logit, not the probability. Cost: one XGB run each.
3. **Per-vector PLS/logistic direction (1–2 comps)**. This folds into #1 as the linear terms.
4. **Whitened cross dots**. Nearly free, but a special case of #1; expected ≈0.
5. Rotation/random oblique projections, raw-dim PCA variants, DeepGBM: not supported for this interaction-driven signal.
