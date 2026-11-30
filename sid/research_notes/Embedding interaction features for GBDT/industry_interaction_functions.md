# Industry user x item embedding interaction functions, and what can become a GBDT feature

Scope: how production ranking/CTR models combine user and item embeddings beyond a plain dot product,
and which forms can be turned into a scalar or low-dimensional feature for our XGBoost model.
Our constraints: 7 user and 7 video 32-d embeddings per row plus per-vector bias scalars; 99% of test
users unseen; test is the 78h after the 72h train window; only row-local features or models fit on
TRAIN (out-of-fold for train rows). Already tried: 49 u_i.v_j dots (+0.0061, off-diagonal pairs carry
it), cosines, dot+bias sums, norms, PCA (+0.0001), k-means TE (+0.00006), 7 Hadamard pairs (slightly
negative), self dots (slightly negative), max/mean/std of the 49 dots (negative).

Method note: primary PDFs were downloaded from arXiv and their text was grepped. Numbers below are
copied from that text. Anything recalled but not re-verified is in a Gaps list, not under Cited Findings.

## Q1. Which interaction functions are used in production, and what AUC gains over dot-product baselines are reported?

### Takeaway
Industry has moved from the inner product (FM, DLRM) to parameterised interactions: field-pair matrices
(FmFM/FiBiNET u^T W_ij v), cross layers (DCN-v2 x0 * (W x + b)), and gating (MaskNet, PEPNet). On public
benchmarks, once everything is tuned, the gains over a tuned inner-product + DNN model are small,
around 0.001 to 0.003 AUC. The large production wins reported (DCN-v2 at Google, PEPNet at Kuaishou) are
against an MLP baseline, or come from adding personalisation inputs. The interaction layer alone does
not account for them.

### Cited Findings
**Inner product (FM / DLRM)**
- DLRM computes the second-order interaction as dot products between all pairs of embedding vectors, following FM. It then passes those interactions through an MLP. The DLRM paper contrasts this with NCF, which uses an MLP instead of a dot product — [DLRM, Naumov et al. 2019](https://arxiv.org/abs/1906.00091)
- DCN-v2 describes the alternatives this way: "NFM extends FM by replacing the inner-product with a Hadamard product; DLRM follows FM to compute the feature crosses through inner products; these models can only create up to 2nd-order explicit crosses" — [DCN-v2, Wang et al. 2021](https://arxiv.org/abs/2008.13535)

**Bilinear / field-pair matrix: FiBiNET, FwFM, FmFM**
- FiBiNET (Sina Weibo) defines three bilinear interaction types: Field-All p_ij = (v_i . W) ⊙ v_j with one shared W (k x k), Field-Each with W_i per field, and Field-Interaction with W_ij per field pair. It argues that inner and Hadamard products "are too simple to effectively model the feature interactions" — [FiBiNET, Huang et al. 2019](https://arxiv.org/abs/1905.09433)
- FiBiNET shallow models (no DNN): Field-Interaction reached 0.8059 AUC on Criteo vs 0.8021 for Field-All, a gain of +0.0038. On Avazu it went the other way: Field-All 0.7804 vs Field-Interaction 0.7785. With a DNN on top, the three types are within 0.0002 of each other (Criteo 0.8103, 0.8104, 0.8105) — [FiBiNET](https://arxiv.org/abs/1905.09433)
- FiBiNET shallow-model baselines on Criteo: LR 0.7808, FM 0.7923, FFM 0.8001, SE-FM-All (bilinear) 0.8021. Deep models: DeepFM 0.8085, xDeepFM 0.8091, DeepSE-FM-All 0.8103. The bilinear shallow model beats FM (inner product) by about +0.01 AUC. The deep bilinear model beats DeepFM by about +0.002 — [FiBiNET](https://arxiv.org/abs/1905.09433)
- FiBiNET also tested bilinear vs Hadamard on the raw and SENET-weighted embeddings (Table 3). The authors write "we can not draw any obvious conclusions". Shallow combinations span 0.7989 to 0.8037 on Criteo. Deep combinations span 0.8099 to 0.8105 — [FiBiNET](https://arxiv.org/abs/1905.09433)
- FwFM (Yahoo) adds a scalar weight r_{F(i),F(j)} per field pair to the FM dot product. FmFM replaces that scalar with a matrix M_{F(i),F(j)}: the interaction is v_i M_{F(i),F(j)} v_j^T. Degrees of freedom: FM constant, FwFM scalar, FvFM vector (a diagonal M), FmFM full matrix. FmFM reportedly outperforms FFM at a fraction of the parameters (14.63M vs 859M on Criteo) — [FmFM, Sun et al. WWW 2021](https://arxiv.org/abs/2102.12994)
- FmFM cost: if each embedding is cached after projection (v_i M is computed once per field pair), FmFM needs about 24.5K FLOPs, the same as FFM. It drops to 8,960 FLOPs if each field keeps only enough dimensions to retain 95% of the variance. FmFM also lets each field use a different embedding dimension — [FmFM](https://arxiv.org/abs/2102.12994)

**Cross networks: DCN, DCN-v2**
- DCN-v2 cross layer: x_{l+1} = x0 ⊙ (W_l x_l + b_l) + x_l. Learned W matrices are "numerically low-rank in practice". This motivates the low-rank version x0 ⊙ (U (V^T x_l)) + b and a mixture of low-rank experts (DCN-Mix), which cut cost by 30% at the same accuracy — [DCN-v2](https://arxiv.org/abs/2008.13535)
- DCN-v2 in production at Google: the baseline was a ReLU MLP. DCN-v2 improved AUCLoss (1 - AUC) by 0.6% relative, where "a gain of 0.1% on AUCLoss is considered a significant improvement". Online key metrics also improved significantly. It is deployed in "quite a few learning to rank systems across Google" — [DCN-v2 §8](https://arxiv.org/abs/2008.13535)
- On Criteo, DCN-v2 treats a 0.001 AUC improvement as significant. Gains shrank as cross layers were added, which "suggests the contribution from that of higher-order crosses is less significant than those from lower-order crosses" — [DCN-v2](https://arxiv.org/abs/2008.13535)

**Open benchmarks (BARS / FuxiCTR): how much the interaction form matters once tuned**
- BARS Criteo_x4 (dim=16), AUC %: LR 79.34, FM 80.86, FwFM 81.12, FFM 81.13, HOFM 81.07, AFM 80.60, NFM 80.93, DNN 81.40, WideDeep 81.42, IPNN 81.42, DeepFM 81.43, DCN 81.44, xDeepFM 81.43, AutoInt+ 81.32, FiBiNET 81.31, FiGNN 81.38, ONN 81.48 (best), InterHAt 81.04 — [BARS-CTR, Zhu et al. 2021](https://arxiv.org/abs/2009.05794)
- BARS Avazu_x4 (dim=16), AUC %: LR 77.75, FM 78.87, FwFM 79.07, FFM 79.31, DNN 79.28, DeepFM 79.30, DCN 79.31, xDeepFM 79.33, AutoInt+ 79.02, FiBiNET 79.53, ONN 79.92. At dim=40: FiBiNET 80.03 (best), ONN 80.01 — [BARS-CTR](https://arxiv.org/abs/2009.05794)
- BARS conclusion: "after exhaustive retuning, we found that the differences among the state-of-the-art models become small… IPNN, DeepFM, DCN, xDeepFM, and ONN all achieve the same level of accuracy (~0.814 AUC) on Criteo". They ran DCN 544 times on Criteo and 496 times on Avazu "yet only make indistinguishable differences compared to DeepFM". Some newer models (InterHAt, AFN+, LorentzFM) score below earlier ones — [BARS-CTR](https://arxiv.org/abs/2009.05794)
- Pattern in that table: going from shallow FM (inner product) to FwFM or FFM (field-aware) is worth +0.2 to +0.4 AUC points on both datasets, while the deep models differ from each other by about 0.1 points — [BARS-CTR](https://arxiv.org/abs/2009.05794)

**Gating / personalisation: MaskNet, PEPNet (Kuaishou)**
- MaskNet (Sina Weibo) uses an instance-guided mask: an MLP computes a mask from all input embeddings and multiplies it element-wise into the embedding layer and the hidden layers. This makes each MaskBlock "a mixture of additive and multiplicative feature interactions" — [MaskNet, Wang et al. 2021](https://arxiv.org/abs/2102.07619)
- PEPNet (Kuaishou, KDD 2023) has two parts. EPNet gates the bottom embeddings using domain-side features. PPNet gates each task tower's hidden units with user- and item-ID-derived priors, through a gate network that outputs 2·sigmoid, giving scales in [0, 2] — [PEPNet, Chang et al. 2023](https://arxiv.org/abs/2302.01115)
- PEPNet offline result on Kuaishou data: GAUC improves by about +0.01 (domain A) and +0.02 (domains B and C) over baselines including DeepFM, DCN and xDeepFM. Example baseline AUCs in domain A for the Like task: DeepFM 0.8606, DCN 0.8687, xDeepFM 0.8706 — [PEPNet](https://arxiv.org/abs/2302.01115)
- PEPNet online A/B: watch time +1.25%, +1.93% and +2.12% in the three tabs; likes +1.08% to +2.11%. "0.1% increase in Watch Time is considered an effective improvement in Kuaishou". Deployed to more than 300M daily users — [PEPNet](https://arxiv.org/abs/2302.01115)

**ShareChat specifically**
- ShareChat's neural ranker is an MMoE that "allows for additional dot & cross layers [DCN-v2] to capture such interaction before passing them to experts" — [ShareChat FIRE'23, Jeunen et al.](https://arxiv.org/abs/2312.01760)

**Dot product vs learned MLP similarity**
- NCF replaces the dot product with an MLP over the pair of embeddings — [DLRM paper, related-work section](https://arxiv.org/abs/1906.00091)

### Inferences
Catalogue for our setting. "Realisable" means the form can be produced under our rules, either row-local or as a small model fit on train with out-of-fold scores.

| Form | Formula for one (u_i, v_j) pair | GBDT feature? | Cost | Expected value for us |
|---|---|---|---|---|
| Inner product (FM, DLRM) | u_i . v_j | Already done (49 dots) | none | Our biggest win so far (+0.0061) |
| FwFM | r_ij · (u_i . v_j) | Adds nothing to a tree. A constant scale on a feature does not change its splits. | none | ~0 |
| FvFM (diagonal) | Σ_k d_ij[k] u_i[k] v_j[k] = Hadamard product reweighted by a learned vector | Yes. Fit d_ij by logistic regression on the 32 Hadamard terms of each pair (out-of-fold), output one scalar per pair | tiny (49 LRs x 32 weights) | Plausible. It compresses the 32 Hadamard dims that hurt XGB as raw columns into one scalar that is already supervised. |
| FmFM / FiBiNET field-interaction bilinear | u_i^T W_ij v_j, with W_ij full 32x32 or low rank | Yes. Fit on train out-of-fold; feed 1 scalar per pair, or 1 summed score | moderate (49 x 1024 params at full rank; low rank r=4 gives 49 x 256) | Best-supported candidate: it is the direct generalisation of our winning feature, and FiBiNET reports +0.004 for field-pair W over shared W in shallow models |
| Single bilinear across all pairs | Σ_ij u_i^T W_ij v_j = [u_1..u_7]^T W [v_1..v_7], W 224x224 at low rank | Yes. One OOF logit, as a stacked feature | moderate | Essentially a learned two-tower trained on our label. Probably the strongest single stacked feature. |
| DCN-v2 cross | x0 ⊙ (W x + b) over the concatenated 448 dims + biases | Only as a stacked OOF score from a small DCN, or as its low-rank projections | moderate to high (GPU optional) | Google's +0.6% relative AUCLoss was measured against an MLP. Against a GBDT that already has the 49 dots, the gain should be much smaller. |
| AutoInt / attention | softmax attention across field embeddings | Only as a stacked score | high | BARS: AutoInt+ scored below DeepFM and DCN after tuning. Low priority. |
| MaskNet / PEPNet gating | an MLP on the user (or item) side outputs scales for the other side's embedding or the hidden layers | Partly. A gate is a learned function of one side that scales the other side, and a tree can approximate it by splitting on user-side features and then on the dot. The full model works only as a stacked score. | high | Kuaishou's gains (+0.01 to +0.02 GAUC) come from personalised priors such as user and item IDs, which are mostly unavailable for unseen test users |
| Target attention (DIN/DIEN/TWIN) | attention of the candidate over the user's behaviour sequence | Not realisable. We have no per-user sequence beyond the 7 precomputed vectors, and request/session grouping is banned. | n/a | n/a |

Other inferences:
- The 49-dot result looks like the move from FM to FwFM/FFM in BARS, the step that gave the largest gain on both datasets (+0.2 to +0.4 AUC points). Off-diagonal pairs carrying the signal is what field-pair-specific interaction would predict. The next step along that line is field-pair *matrices* (FmFM / FiBiNET-Interaction), not more summary statistics of the dots.
- Hadamard products as 32 raw columns slightly hurt, which matches the FiBiNET finding that Hadamard and bilinear variants are interchangeable inside a deep model but differ when the model is shallow. A GBDT behaves like a shallow model here. It cannot form linear combinations across columns, so it needs the projection (the Σ_k w_k u_k v_k sum) done for it.
- Low rank is enough. DCN-v2 found the production cross matrices numerically low-rank, and FmFM keeps 95% of the variance with 2 to 14 dimensions per field. A rank-2 to rank-8 W_ij per pair should capture most of the signal and keeps overfitting risk on 72h of train low.

### Gaps
- I did not extract the AUC tables from the FmFM paper (the PDF text extraction lost the table bodies). FmFM's claim to beat FFM is from its text, not from numbers I verified.
- BARS v1 (Table 3) has no DCN-v2, DLRM or FmFM rows. The later BARS paper (arXiv 2205.09626) may have them, but I did not verify those rows. A search snippet suggested FmFM scores about 81.24 on Criteo, but the table header was garbled, so treat that number as unverified.
- MaskNet's Criteo and Malware AUC numbers were not extracted.
- No paper reports a learned interaction against a GBDT that already has explicit dot-product features. Every comparison above is NN against NN.

## Q2. Which production systems feed embedding-derived scores into a tree or second-stage model, what exactly is fed, and what gain?

### Takeaway
Feeding another model's score into the ranker as a feature is standard practice. YouTube passes candidate-generation scores to its ranker. Airbnb fed embedding similarities into its GBDT ranker, and later fed GBDT leaf IDs plus an FM prediction into its neural network. Facebook used GBDT leaves as input to LR. ShareChat reports that GBDTs struggle with raw embeddings, and that an aggregated dot product (candidate · mean of history embeddings) is the form that works.

### Cited Findings
- YouTube (Covington et al., RecSys 2016): "We have also found it crucial to propagate information from candidate generation into ranking in the form of features, e.g. which sources nominated this video candidate? What scores did they assign?" The ranker's other features include "time since last watch" and "# previous impressions". The candidate generator scores a video by the softmax of v_j . u (a user/context embedding dotted with a video embedding) — [Deep Neural Networks for YouTube Recommendations](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/45530.pdf)
- YouTube also writes that ranking "is also crucial for ensembling different candidate sources whose scores are not directly comparable" — [Covington 2016](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/45530.pdf)
- Airbnb (Haldar et al., KDD 2019 / arXiv 2018): an intermediate network was fed GBDT leaf indices (one categorical per tree) and the prediction of a 32-d FM model that mapped queries and listings into a shared space. The final DNN still takes outputs of other models as features, including "Similarity of the listing to the past views of the user, computed based on co-view embeddings" — [Applying Deep Learning to Airbnb Search](https://arxiv.org/abs/1810.09591)
- Airbnb: "Replacing the manual scoring function with a gradient boosted decision tree (GBDT) model gave one of the largest step improvements in homes bookings in Airbnb's history". The FM and GBDT models had test performance "comparable to the NN, [but] the listings up-ranked by them were quite different", which motivated stacking their outputs — [Airbnb 2018](https://arxiv.org/abs/1810.09591)
- Airbnb (Grbovic & Cheng, KDD 2018 best applied paper) fed embedding-similarity features into the search ranker. They include EmbClickSim (similarity of the candidate to listings the user clicked), EmbSkipSim (similarity to listings the user skipped) and EmbLongClickSim. These features are named in secondary summaries of the paper; I could not open the original — [KDD 2018 paper page](https://www.kdd.org/kdd2018/accepted-papers/view/real-time-personalization-using-embeddings-for-search-ranking-at-airbnb)
- Facebook Ads (He et al., ADKDD 2014): each boosted tree becomes a categorical feature whose value is the index of the leaf the example lands in, and these are one-hot encoded into logistic regression. The hybrid beats either model alone "by over 3%" in Normalized Entropy. "Features capturing historical information about the user or ad dominate other types of features"; the top 10 features account for about half of total importance, and the last 300 for under 1% — [Practical Lessons from Predicting Clicks on Ads at Facebook](https://quinonero.net/Publications/predicting-clicks-facebook.pdf)
- ShareChat (FIRE'23) compared CatBoost with an MMoE on about 2B rows and about 500 features, including embeddings, for short-video ranking. Video Play ROC-AUC: MMoE 0.8096 vs CatBoost 0.7907. Like: 0.9420 vs 0.9388. Share: 0.9317 vs 0.9236 — [ShareChat FIRE'23](https://arxiv.org/abs/2312.01760)
- ShareChat builds its history feature as h_i = v_i · (1/n) Σ_j v_ij: the dot product of the candidate's embedding with the mean embedding of the user's last 20 engaged items. Removing it drops AUC, and the drop is larger for MMoE than for CatBoost. They attribute the NN's advantage mainly to "better handling of historical categorical features due to embeddings" and scale. They note it is "difficult to perform such complex aggregations of learnable embeddings" in CatBoost — [ShareChat FIRE'23](https://arxiv.org/abs/2312.01760)
- ShareChat scaling (Table 3, Video Play AUC): CatBoost 0.7876 at 18M rows, 0.7907 at 75M, 0.7912 at 110M. MMoE 0.7903 at 20M, 0.8048 at 300M, 0.8065 at 9B. "Catboost stagnates more quickly" — [ShareChat FIRE'23](https://arxiv.org/abs/2312.01760)
- ShareChat chose CatBoost among GBDT libraries partly because it "offers support for raw categorical variables, embedding features", and controlled its interaction capacity with max_ctr_complexity — [ShareChat FIRE'23](https://arxiv.org/abs/2312.01760)

### Inferences
- Under our rules, the production pattern of training a small embedding-interaction model and feeding its score to the GBDT maps directly onto an out-of-fold stacked feature: a learned bilinear or two-tower logit trained on train folds only. YouTube's "scores they assigned" and Airbnb's "FM prediction" are both this pattern.
- ShareChat's numbers suggest a GBDT on raw embeddings leaves AUC unclaimed, about 0.015 to 0.019 on Video Play at their scale. Our "raw 448 dims add nothing to XGB" finding agrees. The fix that works in production is to hand the tree pre-reduced interaction scalars. Our 49 dots already do this; a supervised bilinear score is the next step.
- Facebook's leaf-to-LR direction (GBDT feeding a linear model) is the reverse of what we need. It does suggest that a final linear or LR layer over [XGB margin, bilinear OOF score] is a cheap blend.

### Gaps
- I could not access the full Grbovic & Cheng KDD 2018 paper. Its feature-importance ranks for EmbClickSim and the other features, and its online DCU/NDCG gains, are not verified here. The Medium post returned 403.
- I found no primary Pinterest source (PinSage or PinnerSage similarity features in the Homefeed ranker) within the call budget.
- I found no ByteDance/TikTok or WeChat Channels primary paper describing embedding similarity as a feature into a tree model. Monolith is about collisionless embedding tables and real-time training, not interaction functions — [Monolith](https://arxiv.org/abs/2209.07663)

## Q3. Learned bilinear / low-rank projection scores trained on the train window as stacked features: evidence and pitfalls

### Takeaway
The supporting evidence is indirect. Production rankers routinely use scores from other models as features (YouTube, Airbnb), and low-rank bilinear forms are enough (DCN-v2, FmFM). The main risks are self-leakage when the score is computed for train rows in-sample, and drift between the 72h train window and the 78h test window.

### Cited Findings
- DCN-v2's learned cross matrices in a production model show fast singular-value decay, so a low-rank U V^T loses little. A mixture of low-rank experts kept accuracy at 30% lower cost — [DCN-v2](https://arxiv.org/abs/2008.13535)
- FmFM: a field-pair matrix can be applied as a cached projection (v_i M_ij computed once), so a bilinear score costs about the same as a dot product — [FmFM](https://arxiv.org/abs/2102.12994)
- Airbnb hit the overfitting risk directly. Training listing-ID embeddings on bookings improved training NDCG with no gain on test, because "the embeddings need substantial amounts of data per item to converge", and they abandoned the approach — [Airbnb 2018](https://arxiv.org/abs/1810.09591)
- Facebook: data freshness matters. Picking the optimal handling for data freshness, learning-rate schema and sampling "improve the model slightly, though much less than adding a high-value feature" — [Facebook 2014](https://quinonero.net/Publications/predicting-clicks-facebook.pdf)
- ShareChat: batch-trained content embeddings mature slowly. Real-time embeddings need only 20% of the interactions that batch learning needs to reach maturity. Batch embeddings have norms up to 5x higher for high-impression posts than for low-impression posts. They describe the dot product between user and item embeddings as "a common method to prioritize content", and say most embedding recommenders rely on the 2-norm — [Monitoring the Evolution of Behavioural Embeddings, ShareChat 2023](https://arxiv.org/abs/2312.15265)

### Inferences
- Leakage pitfall: a bilinear W fit on all of train and then applied to train rows makes the stacked feature over-confident on train, and XGB over-trusts it. The model has to be fit out-of-fold within train and then refit on all of train for test. Folds should follow the hive's time-aware K4 split so the OOF score sees the same train-to-future gap the test score will.
- Overfitting pitfall: the inputs are fixed precomputed vectors, not ID embeddings, so the Airbnb ID-overfitting problem is much smaller. A 49 x 32 x 32 full-rank W (50K parameters) is still worth regularising: use low rank r ≤ 8 or L2. ShareChat's norm-vs-impressions effect suggests also feeding the score as a cosine-normalised variant, or in addition to the norms already in the model.
- A single OOF score from a joint bilinear model over all 7x7 pairs (a "learned two-tower head") is the cheapest test. It takes one extra column, can be fit on CPU in minutes with logistic regression on the low-rank outer-product features or a tiny PyTorch model, and is directly comparable to the champion under the hive's +0.0003 and 3-of-4-folds rule.

### Gaps
- I found no published ablation of a learned bilinear OOF score as a GBDT input against raw dot features. The expected gain for us is unknown and has to be measured.

## Q4. ShareChat / Moj specific: how they use user and video embeddings

### Takeaway
ShareChat's production ranker is an MMoE neural model with DCN-v2-style dot and cross layers. User history enters as a dot product between the candidate and the mean of the last 20 engaged items. Their published comparison shows CatBoost trailing the MMoE by 0.003 to 0.019 AUC, and they attribute the gap mainly to embedding handling and data scale.

### Cited Findings
- Setting: over 180M MAU, over 200M sessions a day, 18+ languages. About 2B training points, about 5% with at least one positive. Signals: like, share, favourite, click (explicit) and video play (implicit), each a separate task — [ShareChat FIRE'23](https://arxiv.org/abs/2312.01760)
- The MMoE allows "dot & cross layers [32: DCN-v2]" before the experts. MaskNet is also cited — [ShareChat FIRE'23](https://arxiv.org/abs/2312.01760)
- History feature: the candidate embedding dotted with the mean of the last 20 interacted-item embeddings (Eq. 1). Ablating it lowers AUC for both model families — [ShareChat FIRE'23](https://arxiv.org/abs/2312.01760)
- GBDT limits they list: GBDTs "don't learn internal embedding representation", which makes diversity methods such as DPP and MMR harder. GBDTs "require a lot of feature engineering" to use interaction history — [ShareChat FIRE'23](https://arxiv.org/abs/2312.01760)
- Cost: CatBoost on 4x T4 is the cheapest configuration (normalised total cost 1.00). MMoE on TPU v2-8 costs 1.06 — [ShareChat FIRE'23](https://arxiv.org/abs/2312.01760)
- Content-embedding dynamics: real-time embeddings converge with 20% of the interactions batch embeddings need. Batch embeddings show norm inflation of up to 5x with impressions, so dot-product rankings partly reflect popularity through the norm — [ShareChat 2312.15265](https://arxiv.org/abs/2312.15265)

### Inferences
- The competition's 7 user and 7 video vectors with one bias scalar per vector look like outputs of 7 separately trained latent models (MF-style, u.v + b_u + b_v). This is consistent with ShareChat's description of dot-product-based feed models. Comparing a dot to its cosine is a cheap row-local popularity-vs-affinity split, and the hive has already tried it.
- ShareChat's own GBDT-vs-NN gap of 0.019 Video Play AUC shows how much "learning on embeddings" can add over a GBDT. Short of building an NN path, a stacked bilinear or MMoE-lite OOF score is the way to capture part of that inside XGB.

### Gaps
- I found no Moj-specific paper. No ShareChat source says what the 7 embedding families in this competition are.
- I did not search ShareChat's engineering blog (Medium) for ranking architecture posts; Medium blocked one fetch with a 403.

## Q5. Cold-start (unseen users): which interaction forms generalise?

### Takeaway
The production pattern for cold start is to fall back on content- or type-level embeddings and to rely on shared, non-ID parameters. Interaction forms whose parameters are shared across users (a field-pair W_ij, cross weights, gates computed from user features) transfer to unseen users. Anything keyed on user ID does not. Our user vectors are precomputed, so a learned W_ij applied to them stays row-local and does not depend on the user's identity.

### Cited Findings
- Airbnb's cold-start listings get an embedding by averaging the 3 geographically closest listings of the same type and price range that already have embeddings. Airbnb also built user-type and listing-type embeddings (UserTypeListingTypeSim) to cover sparse users. This comes from search summaries of the Airbnb blog and KDD 2018 paper — [Airbnb blog (403 on fetch)](https://medium.com/airbnb-engineering/listing-embeddings-for-similar-listing-recommendations-and-real-time-personalization-in-search-601172f7603e); [KDD 2018 paper page](https://www.kdd.org/kdd2018/accepted-papers/view/real-time-personalization-using-embeddings-for-search-ranking-at-airbnb)
- Airbnb: listing-ID embeddings trained on the ranking label overfit because there are too few examples per item. ID-keyed parameters generalise poorly — [Airbnb 2018](https://arxiv.org/abs/1810.09591)
- YouTube: users strongly prefer fresh content, and the model uses an "example age" feature to represent time-dependent popularity, together with features like time since last watch — [Covington 2016](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/45530.pdf)
- PEPNet: "Although new users and items continue to appear, older ones may expire or become cold." Its gains depend on personalised priors such as user ID and item ID fed into the gates — [PEPNet](https://arxiv.org/abs/2302.01115)
- ShareChat: on short-video platforms "we cannot rely on historical user interaction data" for new uploads, and embeddings for new items are immature, with the gap closing 5x faster under real-time updates — [ShareChat 2312.15265](https://arxiv.org/abs/2312.15265)

### Inferences
- For a test set where 99% of users are unseen, a feature is safe to the extent that it is a function of the row's vectors through shared weights, never of user identity. Under that test:
  - Safe: dots, cosines, learned W_ij bilinear scores, DCN-style crosses on the vectors, and OOF stacked scores trained on vectors.
  - Unsafe: target encoding or k-means target encoding keyed on users. A cluster ID is keyed on vectors, not identity, so it is technically safe, but the hive measured only +0.00006 from it.
- Unseen users' vectors were presumably produced by the latent models with little history, so their norms and bias scalars may be distributed differently from train users' (ShareChat: norms rise with impressions). Cosine and bias-free versions of any new bilinear score should generalise better than raw dots. Check the norm distribution shift between train and test users before adopting a norm-sensitive feature. This only describes the test feature distribution and fits nothing, so it does not use banned test statistics.
- Gating forms (PEPNet, MaskNet) get much of their gain from ID priors and are the least likely to transfer here.

### Gaps
- I did not retrieve primary cold-start-specific papers (for example DropoutNet, NeurIPS 2017, or meta-embedding approaches) within the call budget, so I give no quantified evidence on which interaction form degrades least for new users.
- I found no published study measuring dot-product versus bilinear-interaction degradation on unseen users.
