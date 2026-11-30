# Discretizing / neighbour-encoding precomputed embeddings into ranking features (semantic IDs, PQ, k-means codes, LSH, kNN label features)

Context used for judging applicability: XGBoost on rows with 7x32-d user and 7x32-d video embeddings, ROC-AUC, 99% unseen test users, test = 78h right after 72h train. Only row-local features + train-only (OOF, time-block) statistics allowed. Already tried: MiniBatchKMeans k=64/512 cluster-ID TE (+0.00006), PCA (+0.0001), 49 user x video dot products (+0.0061).

## Q1. Semantic IDs: how they are built, codebook sizes, and evidence vs random IDs / raw embeddings

### Takeaway
Semantic IDs are hierarchical codes from residual quantization (RQ-VAE or RQ-KMeans) of a frozen content embedding: typically 3-8 levels, with 256-8192 codes per level. In industrial DNN rankers they beat random-hashed item IDs by about 0.03-0.1% overall and by much more on new or cold items (Meta: -0.41% NE on new items; Kuaishou QARM: +0.1-0.35 pp AUC). The gain only shows up when codes go through learnable embedding tables as prefix n-grams. Single code tokens with no user history did worse than random hashing at YouTube, and the dense embedding as a plain input added almost nothing in QARM.

### Cited Findings
**YouTube / Google, "Better Generalization with Semantic IDs" (Singh et al., 2023)**
- Build: RQ-VAE with L=8 levels and K=2048 codes per level on a 2048-d VideoBERT-style audio+visual video embedding. β=0.25 commitment, and dead codes are reset to batch samples. — [arXiv 2306.08121 HTML](https://arxiv.org/html/2306.08121v2)
- The hierarchy is real. Videos sharing a 1-code prefix have mean cosine 0.41 (sub-tries of 150k-450k videos), 2-code 0.68 (20-150 videos), 3-code 0.91 (1-5 videos), 4-code 0.97 (1 video). — [arXiv 2306.08121](https://arxiv.org/html/2306.08121v2)
- How fed to the ranker: per-level unigram tables (8xK rows), non-overlapping bigrams (4xK² ≈ 16.8M rows), or SentencePiece (SPM) learned variable-length pieces. N-grams are capped at N≤2 because tables grow as K^N. The baseline is random hashing into O(10M) buckets for O(100M) videos. — [arXiv 2306.08121](https://arxiv.org/html/2306.08121v2)
- Results (reported only as bar charts, no exact numbers in text):
  - The dense content embedding as input (no ID) is worse than random-hash IDs overall and on cold-start. It only beats them with 1.5-2x deeper towers.
  - Unigram/bigram SIDs without user history are worse overall than random hashing. With user history they clearly beat it.
  - SPM beats N-gram at larger table sizes, especially on new-video CTR, while N-gram is slightly better at small tables.
  - A 0.1% CTR-AUC change counts as significant. — [arXiv 2306.08121](https://arxiv.org/html/2306.08121v2)
- The paper reports no k-means, LSH or PQ baseline. It only remarks that PQ lacks hierarchical semantics. — [arXiv 2306.08121](https://arxiv.org/html/2306.08121v2)

**Meta, "Enhancing Embedding Representation Stability in Recommendation Systems with Semantic ID" (2025)**
- Build: RQ-VAE on content-understanding embeddings, β=0.5. Offline: L=3, K=2048, trained on 3 months of item embeddings. Production: L=6, K=2048, prefix-5gram, hashed into a ~50M-row table. The RQ-VAE is frozen after training. — [arXiv 2504.02137](https://arxiv.org/html/2504.02137v1)
- "Prefix-ngram" means one sparse feature per prefix length i=1..n: (c1), (c1,c2), (c1,c2,c3), and so on. Each is a hierarchical categorical, and it is the only parameterization covering every granularity. — [arXiv 2504.02137](https://arxiv.org/html/2504.02137v1)
- Train NE gain by parameterization (negative is better; 0.02% is significant at Meta):

  | Codebook | Parameterization | NE gain |
  |---|---|---|
  | 2048x3 | trigram only | −0.028% |
  | 2048x4 | all-bigrams | −0.091% |
  | 512x3 | prefix-3gram | −0.034% |
  | 1024x3 | prefix-3gram | −0.097% |
  | 2048x3 | prefix-3gram | −0.141% |
  | 2048x5 | prefix-5gram | −0.208% |
  | 2048x6 | prefix-6gram | −0.215% |

  Bigger codebooks and more prefix levels help monotonically, and gains saturate around 5-6 levels. — [arXiv 2504.02137](https://arxiv.org/html/2504.02137v1)
- Eval NE vs random hashing by segment: all items −0.05%, head 0.00%, tail −0.04%, items seen in training −0.03%, **new items −0.41%**. So almost all the gain is generalization to unseen or rare items. — [arXiv 2504.02137](https://arxiv.org/html/2504.02137v1)
- Production: +6 sparse SID features gave eval NE −0.071%. One sequential SID feature (user history) gave −0.123%. The online top line was +0.15%. Prediction instability (A/A difference) fell 43%. SID prefix features ranked as the top sparse features by importance. — [arXiv 2504.02137](https://arxiv.org/html/2504.02137v1)

**Kuaishou OneRec (2025): RQ-KMeans**
- Build: residual k-means. Each level runs plain k-means on the residual left after subtracting the previous level's centroid. L=3 levels, 8192 codes per level. The input is collaborative-aligned multimodal embeddings: miniCPM-V-8B with a QFormer, trained with an item-to-item contrastive loss on behaviour-similar pairs from user-to-item and Swing item-to-item retrieval. — [OneRec Technical Report, arXiv 2506.13695](https://arxiv.org/html/2506.13695v4)
- RQ-KMeans vs RQ-VAE: reconstruction loss 0.0410 vs 0.0548 (−25%), codebook utilisation 1.0/1.0/1.0 vs 1.0/0.996/0.996, and higher token entropy per level. No downstream ranking comparison is given. — [arXiv 2506.13695](https://arxiv.org/html/2506.13695v4)
- Growing the codebook from 8K to 32K improved the generative recommender's long-view rate by +2.48% and its P-score by +4.75%. — [arXiv 2506.13695](https://arxiv.org/html/2506.13695v4)

**Kuaishou QARM (2024): codes as ranking features, the closest analogue to our setup**
- Pipeline: align the multimodal representation to behaviour pairs with a batch-contrastive loss, then quantize two ways. The "VQ code" is the IDs of the item's top-K=25 nearest items in the aligned space, i.e. a kNN code. The "RQ code" is L=6 levels of residual k-means, d=64. Codes go into learnable ID tables for the target item and the user's history. A CrossNet builds target-aware sequences of history items whose RQ codes match the target's at 1 or 2 levels. — [arXiv 2411.11739](https://arxiv.org/html/2411.11739v1)
- Offline AUC gains in percentage points over baseline:

  | Task | + aligned dense rep | + VQ code | + RQ code | + both |
  |---|---|---|---|---|
  | Ads CTR | +0.02 | +0.11 | +0.10 | +0.18 |
  | Shopping CTR | −0.03 | +0.09 | +0.12 | +0.23 |
  | Shopping CTCVR | −0.07 | +0.19 | +0.18 | +0.35 |

  Gains grow with VQ length (K=5: +0.02, K=25: +0.09 on Shopping CTR) and with code dimension (d=16: +0.11, d=64: +0.18). — [arXiv 2411.11739](https://arxiv.org/html/2411.11739v1)
- Online cold-start ad revenue was +9.6-9.7%, vs +2-3% for other ads. — [arXiv 2411.11739](https://arxiv.org/html/2411.11739v1)

**TIGER (Rajput et al., 2023; generative retrieval, not ranking)**
- Build: Sentence-T5 768-d embedding → RQ-VAE (MLP 512-256-128 → 32-d latent), 3 levels x 256 codes, plus a 4th disambiguation token for collisions. The codebook is k-means-initialised on the first batch to avoid collapse. — [arXiv 2305.05065](https://arxiv.org/html/2305.05065)
- ID-scheme ablation, Recall@5:

  | Dataset | Random ID | LSH SID | RQ-VAE SID |
  |---|---|---|---|
  | Beauty | 0.0296 | 0.0379 | 0.0454 |
  | Sports | 0.0070 | 0.0215 | 0.0264 |
  | Toys | 0.0362 | 0.0412 | 0.0521 |

  So LSH codes capture much of the benefit, and RQ adds roughly 20-25% more. — [arXiv 2305.05065](https://arxiv.org/html/2305.05065)
- A later short-video search paper (SID-Coord) uses prefix-ngram as its baseline and reports +0.33% AUC overall and +0.42% on long-tail on top of it. — [arXiv 2604.10471](https://arxiv.org/pdf/2604.10471) (snippet only, not read in full)

### Inferences
- Every reported win is in a DNN, where SIDs replace or augment a memorising item-ID embedding and the gain concentrates on new or tail items. Absolute overall gains are about 0.03-0.2% AUC/NE, the same order as our +0.0001 polish steps. The cold-item portion is the big number.
- Our analogue to "new items" is the 99% unseen test users. A user-side SID acts as a shareable "user-type ID" whose label statistics transfer to unseen users. That is the main reason SIDs could matter here.
- Two features of the winning setups are missing from our k-means try:
  - Hierarchy plus multiple granularities. Prefix-ngram beats trigram-only (−0.141% vs −0.028%), and 2048x3 beats 512x3 (−0.141% vs −0.034%).
  - Interaction with the other side: user history in YouTube, target-aware code matching in QARM.

  A single flat k=64 or k=512 code is roughly Meta's "512x1 unigram" regime, which sits at the weak end of every table.
- In GBDT there is no embedding table, so the SID's equivalent is target / count encoding of each prefix level. With smoothing toward the parent prefix, that is a hierarchical-Bayes backoff.

### Gaps
- No primary source reports semantic IDs used as GBDT features (TE of prefixes) with an ablation. All published numbers are from DNN embedding tables.
- The YouTube paper gives SPM / n-gram / dense results only as figures. I found no exact AUC deltas in the text.
- I did not read in full a ByteDance-specific semantic-ID-as-ranking-feature paper with numbers.

## Q2. Joint user-code x video-code CROSS features (pair-level target rates)

### Takeaway
Industrial evidence points to codes paying off when crossed with the other side (target-aware matching, user-history x item-code), not as single-side marginals. KKBox shows single-side cluster features are a weaker substitute for the raw latent vectors. Our dot-product win (+0.0061) says the signal is in the user-video interaction, so a single-side cluster TE mostly re-encodes what the bias scalars and raw coordinates already give the trees.

### Cited Findings
- KKBox WSDM Cup 2018, 8th place (Ludewig & Jannach):
  - Users and tracks were clustered separately with mini-batch k-means on ALS latent factors (32-d); the best was k=25. New users and items were assigned to the nearest cluster. Cluster IDs were used as categoricals and as keys for label statistics: repeat ratio, counts, and pair stats (identifier x category).
  - Ablation AUC (competitive / local): Basic 0.67284 / 0.67174; +Cluster 0.68939 / 0.69249 (+0.017 / +0.021); +Latent vectors directly 0.71018 / 0.71187 (+0.037 / +0.040); Final with everything 0.71685.
  - The authors call the cluster gains "only smaller improvements" than the latent features. — [Ludewig & Jannach, WSDM Cup 2018 workshop paper](https://web-ainf.aau.at/pub/jannach/files/Workshop_WSDMCUP_2018.pdf)
- The KKBox play-statistic features included pair features (identifier x category, e.g. user x genre repeat ratio), computed only for non-cold identifiers because they use labels. — [Ludewig & Jannach](https://web-ainf.aau.at/pub/jannach/files/Workshop_WSDMCUP_2018.pdf)
- QARM's CrossNet matches the target item's RQ code at one level or two levels against the user's history codes. That is a user-history x item-code cross, and with VQ codes it gives the largest lifts (+0.18 to +0.35 pp AUC). — [arXiv 2411.11739](https://arxiv.org/html/2411.11739v1)
- YouTube: SID unigram/bigram features help only "with user history", i.e. when crossed with user-side context. Without it they are worse than random hashing. — [arXiv 2306.08121](https://arxiv.org/html/2306.08121v2)

### Inferences
- **Why our k-means TE gave +0.00006:**
  1. It is a lossy summary of vectors the trees already see. KKBox shows clusters are worth less than half the raw-vector gain, and we already feed raw vectors, PCA and dot products.
  2. It is single-side, so the TE gives marginal propensity of a user-type or video-type, which bias-like scalars already carry.
  3. One flat level at k=64 is too coarse to memorise, and k=512 TE on one side is still marginal.
  4. k-means on the concatenation of all 7 L2-normalised sets is dominated by the highest-variance directions, not by what predicts watch.
  5. Possible density mismatch. OOF-block TE for train rows draws from 4/5 of the data while test draws from all of it. That is minor but worth checking.
- **Most promising variant: a pair-cell TE.**
  - Fit codes on one embedding pair at a time (user set i and video set j, e.g. the pairs whose dot products have top gain).
  - Build TE of (u_code, v_code) cells at two granularities: coarse 16x16=256 cells, fine 64x64=4096 cells. Smooth the fine cells toward the coarse cell, and the coarse toward the global prior.
  - Compute OOF by time block, and exclude same-user rows (see Q3).
  - This is the GBDT analogue of QARM's code matching and of KKBox's identifier x category pair stats. It also gives the tree a piecewise-constant estimate of P(watch | user-region, video-region), which dot products only capture as a bilinear form.
- Expected gain is uncertain. Dot products already cover the bilinear part, so only the non-bilinear residual is up for grabs. Before tuning, a cheap check is whether the pair-cell TE has any partial AUC once the dot products are in the model.

### Gaps
- I found no published ablation of pair-level cluster-cross TE vs single-side cluster TE in a GBDT.
- WeChat Big Data Challenge writeups were not located or read in this pass.

## Q3. kNN / neighbour-label features in embedding space

### Takeaway
Mean target of the k nearest training rows is a proven Kaggle and recsys trick: Home Credit 1st place used the mean target of 500 NN; Otto 2nd place called kNN "very good metafeatures"; RIM and TabR do learned versions. Leakage safety is the whole game. Here, OOF must also hold out the user (test users are unseen) and respect time, or the feature will look far better in CV than on test.

### Cited Findings
- Home Credit Default Risk, 1st place (Kaggle discussion 64480): a "very strong" feature was the mean target of each applicant's 500 nearest neighbours in the space of EXT_SOURCE_1/2/3 plus credit/annuity ratio, i.e. a low-dimensional, highly predictive subspace. — [Kaggle discussion 64480 (via search snippet)](https://www.kaggle.com/c/home-credit-default-risk/discussion/64480); replication described in [Medium write-up](https://medium.com/thecyphy/home-credit-default-risk-part-2-84b58c1ab9d5) (secondary)
- Otto Product Classification, 2nd place: "kNN was capable of making very good metafeatures" and "nearest neighbours algorithm should never be underestimated". The solution used OOF kNN predictions and distance-to-nearest-neighbour-of-each-class features. — [Otto 2nd-place interview (mirror)](https://www.cnblogs.com/yymn/p/4573308.html); [Kaggle competition summary](https://wenchenli.github.io/2015/05/kaggle-competition-summary)
- Optiver Realized Volatility, 1st place: a writeup titled "Nearest Neighbors" (aggregating features over neighbouring time-ids/stocks). The page body could not be fetched. — [Kaggle discussion 274970](https://www.kaggle.com/c/optiver-realized-volatility-prediction/discussion/274970)
- KKBox 6th place: a CF score from the top-100 neighbours was among the features of a LightGBM ensemble (best single model public LB 0.726). — [KKBox talk slides (search snippet)](https://kenluck2001.github.io/static/publications/wsdm-kaggle-kenneth.pdf)
- RIM (Qin et al., KDD 2021) retrieves similar rows from the training table with search-engine techniques and models target-row x retrieved-row interactions. A secondary summary reports AUC gains of +1.81% (Tmall), +4.82% (Taobao) and +0.67% (Alipay) on sequential CTR, and +0.16-2.85% on Avazu over feature-interaction baselines. These numbers were not verified against the full paper. — [arXiv 2108.05252](https://arxiv.org/abs/2108.05252); [secondary summary](https://liner.com/review/retrieval-interaction-machine-for-tabular-data-prediction)
- TabR (Gorishniy et al., 2023), "a feed-forward network with a custom k-Nearest-Neighbors-like component", uses neighbours' features and labels, and "even outperforms GBDT models on the recently proposed 'GBDT-friendly' benchmark". — [arXiv 2307.14338](https://arxiv.org/abs/2307.14338)
- QARM's "VQ code" is literally a kNN code: the IDs of each item's 25 nearest items, used as learnable IDs. It gave +0.09-0.19 pp AUC alone, rising with K. — [arXiv 2411.11739](https://arxiv.org/html/2411.11739v1)
- OOF target statistics: for each fold, compute the statistic on the other folds only. The kNN version restricts neighbour search to out-of-fold rows. — [DataCamp: Winning a Kaggle Competition in Python](https://campus.datacamp.com/courses/winning-a-kaggle-competition-in-python/feature-engineering-43ab8287-5e15-4fd2-930f-837293e73473?ex=7)

### Inferences (construction for our constraints)
- **Space.** Use the pair space, not one side.
  - Option A: concatenate [u_i, v_j] for a high-value embedding pair.
  - Option B: the Hadamard product u_i ⊙ v_j (32-d), whose sum is the dot product, so neighbours share "how" they match, not just "how much".
  - Option C: two one-sided kNNs. Find the user's neighbour users, then take their label rate on this video's code (a collaborative-filtering-style neighbour).
- **Label.** Mean watch label of the k nearest training rows, plus count-within-radius and mean distance. Use several k (e.g. 50 / 500), as Home Credit did with 500 and Otto with multiple k.
- **Leakage rules:**
  1. Train rows get neighbours only from other time blocks.
  2. Exclude rows of the same user (group-OOF by user). Test users are 99% unseen, so same-user neighbours would make the feature a user-memorisation proxy that does not exist at test time. This is the largest CV-to-test gap risk, and relevant to our known CV-to-public gap.
  3. Exclude the same row (trivial).
  4. Test rows search all train rows. Either subsample train to the OOF pool size for test, or use fixed k, so neighbour density matches.
- **Cost.** FAISS IVF/flat on a few million 32-64-d vectors is CPU-feasible. Exact k=500 over many rows is the bottleneck, so a subsampled index of 1-2M rows is fine for a smoothed rate.
- **Fit with rules.** This is a statistic fit on TRAIN only and applied row-locally to test. It is allowed. It uses no test labels and no test-set statistics, as long as the index contains only train rows.

### Gaps
- No primary source reports kNN-label features on embedding pairs in a CTR / watch competition with ablation numbers.
- The Home Credit gain magnitude was not found. Kaggle discussion pages could not be fetched directly.
- RIM AUC numbers come from a secondary summary only.

## Q4. LSH / sign-random-projection buckets and product-quantization codes as categorical features

### Takeaway
LSH codes are the cheapest data-independent discretization and recover a large share of the benefit of learned codes (TIGER: LSH SID 0.0379 vs RQ-VAE 0.0454 vs random 0.0296 Recall@5 on Beauty). They are unbalanced on real embeddings and carry no hierarchy. PQ codes are compact but non-hierarchical, and YouTube explicitly prefers RQ for that reason. For a GBDT, the raw random projections (not the sign bits) are probably the more useful object, since they add oblique split directions.

### Cited Findings
- TIGER ablation: LSH SIDs beat random IDs on all 3 datasets but lose to RQ-VAE SIDs on every metric (Sports R@5 0.0215 vs 0.0264; Toys 0.0412 vs 0.0521). — [arXiv 2305.05065](https://arxiv.org/html/2305.05065)
- SimHash / signed random projection keeps sign(r·x) for Gaussian r. The probability that two vectors agree on a bit is 1 − θ/π, where θ is the angle between them. Bits on real embeddings are often skewed, so a median threshold per projection is proposed to balance buckets. — [search summary of SimHash sources and a patent](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11163779) (secondary)
- Product quantization (Jégou et al., 2011) splits a vector into m sub-vectors and k-means-quantizes each separately, typically into 256 centroids. Codes are flat, with no coarse-to-fine order. — [Jégou, Douze, Schmid, "Product Quantization for Nearest Neighbor Search", TPAMI 2011](https://inria.hal.science/inria-00514462) (from prior knowledge, page not re-fetched this pass)
- YouTube SID paper: PQ "lacks hierarchical semantics", which motivated RQ. — [arXiv 2306.08121](https://arxiv.org/html/2306.08121v2)

### Inferences
- **LSH for us:**
  - b=8-12 sign bits per embedding pair give 256-4096 buckets. That is cheap, deterministic and needs no fitting, so there is zero leakage risk.
  - TE of (user-LSH, video-LSH) buckets is a pair-cell feature like Q2's but noisier than k-means cells.
  - Prefixes of the bit string (first 4, then 8 bits) give a crude hierarchy for backoff.
  - Multiple independent hash tables averaged is the standard LSH trick and also reduces TE variance.
- **PQ for us:** the 32-d vectors are small, so PQ's memory advantage is irrelevant. Its sub-vector codes are flat categoricals with no ordering, which is a poor fit for tree TE unless each sub-code is target-encoded. I don't expect a gain over RQ or pair k-means.
- **Raw random projections:** u·r and v·r for random r, or better learned (e.g. CCA / PLS) directions, give the trees oblique splits. Our PCA gain (+0.0001) suggests limited headroom here.

### Gaps
- I found no study of SimHash or PQ codes as GBDT categoricals (TE) with AUC ablations.

## Q5. Why single k-means TE gave almost nothing, and which variant is most likely to work

### Takeaway
The evidence points to four reasons: (a) redundancy with raw vectors and dot products already in the model; (b) single-side marginals where the signal is pairwise; (c) one flat, coarse level with no hierarchy; (d) unsupervised clustering on geometry not aligned with the label. Variants with the best support, ranked: (1) a time- and user-held-out kNN label rate in pair space; (2) hierarchical (residual) pair-cell TE with backoff; (3) label-aligned codes, i.e. quantizing a label-trained projection rather than raw embeddings.

### Cited Findings
- Redundancy: in KKBox, clusters on the same latent factors added +0.017 AUC alone vs +0.037 for the factors themselves, and were the weaker group. — [Ludewig & Jannach](https://web-ainf.aau.at/pub/jannach/files/Workshop_WSDMCUP_2018.pdf)
- Granularity and hierarchy: 512x3 prefix-3gram −0.034% NE vs 2048x6 prefix-6gram −0.215%. Single trigram (no prefix backoff) is only −0.028%. — [arXiv 2504.02137](https://arxiv.org/html/2504.02137v1)
- Alignment: in QARM, quantizing behaviour-aligned representations into codes gave +0.1-0.35 pp AUC, while the same aligned dense vector as an input gave about 0. In OneRec, embeddings are collaboratively aligned (item-to-item contrastive on behaviour pairs) before RQ-KMeans. — [arXiv 2411.11739](https://arxiv.org/html/2411.11739v1); [arXiv 2506.13695](https://arxiv.org/html/2506.13695v4)
- Codes help most on new items (Meta −0.41% NE on new vs −0.03% on seen), i.e. where there is no ID memory. — [arXiv 2504.02137](https://arxiv.org/html/2504.02137v1)
- RQ-KMeans (plain k-means on residuals) beat RQ-VAE on reconstruction (−25%) and on utilisation and entropy. It is easy to fit with sklearn or faiss: no NN training, no collapse. — [arXiv 2506.13695](https://arxiv.org/html/2506.13695v4)

### Inferences (recommended variants, all fit on train only, OOF by time block, grouped by user)
1. **kNN pair label rate.** Top pick; largest expected delta and directly targets the unseen-user regime.
   - Index train rows by [u_i ⊙ v_j] or [u_i, v_j] for the 1-3 most important embedding pairs.
   - Features: mean label at k ∈ {50, 500}, plus mean distance.
   - Exclude same user and same time block. Test queries the full train index (or a size-matched subsample).
2. **Residual pair codes with hierarchical TE.**
   - Per embedding set, run RQ-KMeans with 2-3 levels at k=32-64 each.
   - Form pair cells at each prefix depth: (u_c1, v_c1), then (u_c1c2, v_c1c2).
   - TE each with m-estimate smoothing toward the parent cell. Feed all depths, the "prefix-ngram" analogue. Add per-cell log counts.
   - This attacks redundancy and coarseness simultaneously.
3. **Label-supervised quantization.** Learn a small projection from train only, e.g. a two-tower or the existing NN path's penultimate layer, or PLS/LDA on the pair Hadamard features vs the label. Run (1) or (2) in that space instead of the raw one, which mirrors the QARM/OneRec "align then quantize" step. A related classic is boosted-tree leaf indices as categorical features (Facebook ads, He et al. 2014). That is stated from prior knowledge, not re-verified this pass.
4. **Not recommended:** more single-side k-means, PQ, or bare LSH sign bits. Expected ≤ the +0.00006 already seen.

**Pitfalls**
- Same-user leakage in OOF. Test users are unseen, so features must be computed with user-grouped holdout or CV will inflate.
- Time leakage: neighbours or codes drawn from later blocks than the row.
- Pool-size mismatch: OOF uses 4/5 of train, test uses 5/5.
- Sparse fine cells. Use smoothing and backoff, and add counts as features.
- Codebook collapse or unbalanced buckets: dead codes in RQ-VAE, skewed LSH bits. RQ-KMeans and median thresholds mitigate this.
- Fitting codes or indices on train+test embeddings counts as using test-set statistics, which is banned here. Fit codes on train embeddings only.

### Gaps
- No primary source quantifies semantic-ID or kNN features inside a GBDT on top of raw embeddings plus dot products, the exact regime here. Gains must be measured with our 4-fold keep rule.
- I could not access WeChat Big Data Challenge or ByteDance-specific writeups in this pass.
