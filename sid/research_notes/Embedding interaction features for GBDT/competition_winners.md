# Embedding interaction features for GBDT: what competition winners did

Scope: how top teams in recommendation/CTR competitions turned given or learned embeddings into GBDT features, and how they stacked NN, MF or two-tower scores into GBDTs. Each recipe is judged against our rules: ShareChat watch AUC, 99% unseen test users, test is the 78h after train, train-only or OOF statistics only, no test statistics, no request grouping.

Written 2026-11-24. "Local" means the hive's curated copy under `research/sources/` (paths are relative to that folder). Items the hive already covers in `research/similar-competitions-review.md` and `research/solutions-playbook.md` are only summarised here. The focus is what is new: concrete recipes and numbers.

Budget note: about 20 tool calls. Several primary pages could not be reached and are listed under Gaps: Otto 1st/2nd, H&M 1st Kaggle posts, the Intel ACM paper, aister's KDD Cup 2020 code, and NVIDIA's KDD Cup 2023 write-up.

## Q1. RecSys Challenge 2023 (ShareChat/Moj): what did top teams do with embedding-like features?

### Takeaway
The RecSys 2023 data had no precomputed embedding vectors: 80 masked categorical, binary and numeric features. So no team there published a dot-product or similarity recipe like ours. The only embeddings-into-GBDT recipe in the top 3 is Intel's (2nd): learned GNN node and impression embeddings fed into XGBoost/LightGBM. Their graphs included test rows, which our rules ban, and no ablation gain was found. The sponsor's own production paper (FIRE'23) is the closest evidence for dot-product features. It reports a drop when they are removed, larger for the NN than for CatBoost, with no numbers.

### Cited Findings
- 1st, Layer 6: a Transformer over quantile-binned feature tokens with a contrastive (feature-corruption) loss. Validation logloss: LightGBM 0.3615, XGB 0.3582, supervised Transformer 0.3471, joint training 0.3297. There was no embedding-to-GBDT component. — [Layer 6 paper](https://www.cs.toronto.edu/~mvolkovs/Recsys_2023.pdf) (local: `01-recsys2023-sharechat/recsys2023/papers/01-layer6-robust-user-engagement-transformers.txt`)
- 2nd, Intel "LearningFE", score 5.892977. The final submission is a weighted sum of 3 GBDTs:
  - (1) LightGBM on engineered features;
  - (2) XGBoost plus supervised bipartite-GNN embeddings (supGNN);
  - (3) LightGBM plus similarity-graph GNN embeddings (simGNN) plus self-supervised bipartite-GNN embeddings.
  - "We employ GNN to generate the embedding feature as input of the GBDT model." — [Intel repo README](https://github.com/intel/recsys2023-intel-submission) (local: `01-recsys2023-sharechat/recsys2023/code/intel__recsys2023-intel-submission/README.md`)
- Intel's bipartite graph: nodes are values of the user-like column `f_6` and the ad-like columns `f_2`, `f_4`, `f_16`, and every impression is an edge.
  - simGNN links each impression to its top-100 faiss nearest neighbours and trains a 3-layer GraphSAGE on is_installed.
  - Inference uses a graph that contains test nodes.
  - Each GNN gets a separate GBDT rather than all embeddings going into one model. The blog stresses being able to add models without retraining the old ones.
  - Source: [Intel community blog (via Wayback)](https://community.intel.com/t5/Blogs/Tech-Innovation/Artificial-Intelligence-AI/Team-Intel-Ranked-2-in-ACM-RecSys-Challenge-2023/post/1534325) (local note: `01-recsys2023-sharechat/recsys2023/writeups/02-learningfe-intel.md`)
- ShareChat production (FIRE'23): the history feature is h_i = v_i · mean(v_ij over the last 20 engaged items), a candidate-vs-mean-history dot product. "Removing such features leads to a drop in AUC. We notice a larger drop for MMoE compared to Catboost models." The exact deltas could not be found in the extracted text. Video Play AUC: CatBoost 0.7907 vs MMoE 0.8096. — [arXiv 2312.01760 §4.2.1](https://arxiv.org/html/2312.01760) (local: `01-recsys2023-sharechat/sharechat-papers/papers/2312.01760-gbdt-vs-neural-rankers-sharechat-FIRE23.txt`)
- 9th, Upstage: frequency encoding, denoising, time-aware CatBoost TE, and adversarial-validation feature dropping. No embedding features. — [arXiv 2310.03778](https://arxiv.org/pdf/2310.03778)

### Inferences
- Intel's "one GBDT per embedding family, then a weighted blend" is a pattern we could copy. It suits a future embedding-derived block that is noisy, such as GNN or MF scores, because it keeps the champion XGB untouched. Train-only graphs are allowed for us. Test-node graphs are not.
- FIRE'23 says dot features matter more to NNs than to CatBoost. For us the 49 dots were the biggest single XGB win (+0.0061). That suggests our XGB was starved of interaction structure, not that dots are a GBDT-weak signal.

### Gaps
- No ablation numbers for Intel's GNN embeddings. The ACM paper "Graph Enhanced Feature Engineering for Privacy Preserving Recommendation Systems" (DOI 10.1145/3626221.3627290) was not reachable.
- FIRE'23's exact AUC drop from removing the dot features was not located.

## Q2. WeChat Big Data Challenge 2021/2022: feed embeddings in GBDT vs NN; user-history × item similarity

### Takeaway
The winners were NNs. They used the 512-d feed embedding mainly as initialisation or side input for ID embeddings, and used cosine instead of dot in DIN attention, worth +0.6% uAUC in one ablation row. The documented pure-GBDT pipeline (juzstu, CatBoost) turned embeddings into GBDT features four ways:
- TruncatedSVD of the 512-d vector;
- faiss k-means cluster id as a category;
- per-user, per-action mean of feed embeddings over strictly earlier days;
- the element-wise difference between the current feed and that history mean.

Time-based "days < t" construction kept it leak-free. WBDC 2022 was a multimodal video-classification task, not CTR, so it is not relevant.

### Cited Findings
- WBDC 2021 1st (chenghuige): the official feed_embeddings (512-d, from topic, description, OCR and ASR) were used to initialise, or initialise and freeze, the FeedID embedding. Text side-info was "much weaker than the ID embedding". Frozen-embedding variants did better on cold videos. — [pikachu2 repo](https://github.com/chenghuige/pikachu2/tree/master/projects/ai/wechat/wechat) (local: `02-short-video/wbdc2021/writeups/01-chenghuige-pikachu2.md`)
- WBDC 2021 1st ablation row: "self-attention -> DIN attention, ReLU -> Dice, dot pooling -> cosine pooling" reached 0.7165 uAUC, +0.6%. Cosine was chosen because dot gave large values. — local `02-short-video/wbdc2021/writeups/01-chenghuige-pikachu2.md` (from the [pikachu2 repo](https://github.com/chenghuige/pikachu2/tree/master/projects/ai/wechat/wechat))
- WBDC 2021 tree solution (juzstu, CatBoost; preliminary 0.682, semi-final A board 0.703). Feature recipes:
  - per action type, the mean of the feed embeddings the user acted on in days < t;
  - current feed embedding minus that mean (element-wise difference);
  - TruncatedSVD of the 512-d feed embedding;
  - faiss k-means cluster id;
  - Word2Vec user→feed;
  - user × feed SVD;
  - cold feeds filled with the mean embedding of cold feeds.
  - Target statistics use only days < t for each training day t.
  - No per-feature gain was reported. — [juzstu/WBDC2021_Tree_Solution](https://github.com/juzstu/WBDC2021_Tree_Solution) (local: `02-short-video/wbdc2021/writeups/xx-juzstu-tree-catboost.md`)
- 2nd (zhouyuanzhe): end-to-end learned ID embeddings beat the pretrained vectors, and combining the two helped further. — local `02-short-video/wbdc2021/writeups/02-zhouyuanzhe.md`
- Already in the hive files: Word2Vec trained including test data gave about +1.5pp uAUC (banned for us). KMeans at 6 K values had no reported gain. — `research/similar-competitions-review.md`

### Inferences
- The WBDC "user-history mean embedding" needs a user history. With 99% unseen test users we have none. The transferable form is the item-side mirror: for each video or author seen in train, the mean **user** embedding of past watchers. See recipe R1 below.
- The "difference vector" recipe is the same family as our Hadamard products, which were slightly negative. That is weak evidence against more element-wise vectors in GBDT.

### Gaps
- No WBDC write-up gives a GBDT ablation for the embedding-mean or difference features. The Zhihu write-ups returned 403.

## Q3. Other challenges: RecSys 2020/2021/2024 (Twitter, Ekstra Bladet), KDD Cup 2020, Otto, H&M, Criteo/Avazu

### Takeaway
The repeated pattern is that raw embedding coordinates fed straight into a GBDT rarely help:
- NVIDIA 2020 BERT-32d: no gain;
- H&M 1st: "image and text features didn't help".

What helps is scalar affinity features, which are dots or similarities between a user-side aggregate and an item-side vector:
- Wantedly 2020 3rd: BERT dot products;
- Layer 6 2020/2021: content similarity between the target and the user's history;
- NVIDIA 2020: ALS dot products, +1.3 PRAUC on validation, less on test;
- Otto 3rd: w2v and MF item-item similarities aggregated over the session.

### Cited Findings
- **RecSys 2020 1st, NVIDIA (XGBoost):**
  - Mean DistilBERT tweet embedding reduced to 32-d added to the GBDT: "did not yield an improvement".
  - ALS: because tweets do not overlap between train and test, they put hashtags and links in as artificial items and used user × hashtag/link embedding products. "ALS features improved PRAUC by 1.3 for the like target for validation, however the improvement was lower on the test set."
  - Source: [NVIDIA RecSys 2020 paper](https://github.com/NVIDIA-Merlin/competitions/tree/main/RecSys2020_Challenge) (local: `03-recsys-challenges/2020-twitter/papers/1st-nvidia-gpu-accelerated-fe-training.txt`, lines ~184-204)
- **RecSys 2020 3rd, Wantedly (2-stage LightGBM):**
  - Tweet vectors come from a middle layer of mBERT.
  - User vector = mean of tweets the user engaged with. Author vector = mean of tweets that received engagement.
  - Dot products of these are used as affinity features, plus random-walk-with-restart affinity on the Like graph.
  - Source: [Wantedly slides](https://speakerdeck.com/hakubishin3/a-stacking-ensemble-model-for-prediction-of-multi-type-tweet-engagements-recsys-challenge-2020-3rd-place-solution), [code](https://github.com/wantedly/recsys2020-challenge) (local: `03-recsys-challenges/2020-twitter/writeups/3-wantedly-slides.md`)
- **RecSys 2020 2nd, Layer 6:**
  - "user-tweet ... content similarity between tweets that user has previously created or engaged with and target tweet". The statistics over the whole history then fed a feed-forward model.
  - Adding language-model tweet embeddings to the NN improved average PRAUC and RCE "by over a point". This is an NN result, not GBDT.
  - Source: [Layer 6 2020 paper](https://www.cs.toronto.edu/~mvolkovs/recsys2020_challenge.pdf) (local: `03-recsys-challenges/2020-twitter/papers/2nd-layer6-deep-language-models.txt`)
- **RecSys 2021 3rd, Layer 6:** the same similarity features. XGBoost and NN scores were blended, not stacked. Before fine-tuning, "XGBoost generally outperforms NN but the gains are relatively minor". The language-model embedding went only into the NN. — [Layer 6 2021 paper](https://www.cs.toronto.edu/~cheng/assets/pdf/recsys2021_challenge.pdf) (local: `03-recsys-challenges/2021-twitter/papers/3rd-layer6-user-engagement-dl-lm.txt`)
- **RecSys 2024 1st, team :D:**
  - Stage 1: Transformer, LightGBM LambdaRank and CatBoost. Stage 2: LightGBM stacker over the stage-1 predictions (Optuna). Stage 3: average.
  - Test AUC: Transformer 0.8764, LightGBM 0.8694, CatBoost 0.8691, ensemble 0.8827, i.e. +0.006 over the best single model.
  - Source: [:D slides](https://speakerdeck.com/kfujikawa/enhancing-news-recommendation-with-transformers-and-ensemble-learning) (local: `03-recsys-challenges/2024-ebnerd/writeups/1-team-D-kfujikawa-slides.md`)
- **Otto 3rd (Theo Viel's part):**
  - The XGBoost reranker has about 744 features. Most are "item-item scores between each candidate and the items in the session", for example "w2v similarities, matrix factorization similarity, Chris' covisitation matrices coefficients".
  - These are weighted by position, time and event type, then aggregated.
  - CV 0.5917, LB 0.6028, team blend private 0.60382. No ablation was published.
  - Source: [TheoViel/kaggle_otto_rs](https://github.com/TheoViel/kaggle_otto_rs)
- **H&M 1st** (secondary blog summarising the Kaggle post, discussion/324070):
  - "features created are almost interaction features, image and text features didn't help".
  - Best single LightGBM CV 0.0441 / LB 0.0367. Final 5 LightGBM + 7 CatBoost, LB 0.0371.
  - Two-tower models are not mentioned.
  - Source: [goldandrabbit blog](https://goldandrabbit.github.io/2022/05/15/H&M%20Recommendation%20Competition%20Top1%20%E6%96%B9%E6%A1%88) (search snippet only; the page fetch returned 404)
  - [Upstage arXiv 2310.03778](https://arxiv.org/pdf/2310.03778) describes the same winner as using LightGBM and CatBoost "as a ranker module", which conflicts with the blog's "classifier".
- **KDD Cup 2020 Debiasing 1st (aister):** a secondary write-up describes an item-to-item graph with click co-occurrence edges plus cosine similarity of the given text/image vectors as edges, multi-hop random walks for candidates, then LightGBM. Whether the similarities were also ranker features is unconfirmed. — [besthub write-up (secondary)](https://www.besthub.dev/articles/debiasing-competition-solution-multi-hop-i2i-graph-modeling-for-advertising-recommendation-eaa559dc382c); [aister repo](https://github.com/aister2020/KDDCUP_2020_Debiasing_1st_Place) (the README has no feature details)
- **Criteo 1st (3 Idiots):** GBDT leaf indices fed into an FFM, logloss 0.44613 → 0.44497. This is the reverse direction, trees into a linear/FM model. — [3 Idiots slides](https://web.archive.org/web/2016/https://www.csie.ntu.edu.tw/~r01922136/kaggle-2014-criteo.pdf) (summarised in `research/similar-competitions-review.md`)
- **KKBox 8th ablation:** basic 0.67284 → +clusters 0.68939 → +play statistics 0.70885 → +latent factors 0.71018. That is +0.0013 AUC from SVD latent factors on top of statistics. The SVD was of the user × song matrix. — [WSDM Cup 2018 workshop](https://web-ainf.aau.at/pub/jannach/files/Workshop_WSDMCUP_2018.pdf)

### Inferences
- Our existing result fits the literature exactly: raw dimensions and PCA add almost nothing to XGB (+0.0001), while explicit dots add a lot (+0.0061).
- The next step every winner took was a better **affinity score** that compresses many embeddings into one supervised-relevant scalar, not more geometric transforms (norms, Hadamard, statistics over the dots).
- Several winners aggregated a candidate's similarity to a **set** of vectors: Otto (session items), Wantedly (user's engaged tweets), FIRE'23 (last 20 items). Our analogue is the set of train-period user embeddings who watched or skipped the same video or author. See recipe R1.

### Gaps
- Otto 1st and 2nd, H&M 2nd, and NVIDIA's KDD Cup 2023 (Amazon-M2) write-ups were not retrieved, so it is unconfirmed whether two-tower/SASRec scores were ranker features there. The KDD Cup 2023 10th-place paper ([arXiv 2310.07281](https://arxiv.org/abs/2310.07281)) mentions only "product similarity" features in LightGBM, with no details in the abstract.
- No Avazu writeup with embedding features was found. The hive's notes say the Avazu winners credited count features and FFM.

## Q4. Stacking an NN / FM / two-tower score into a GBDT: documented gains vs blending

### Takeaway
The evidence is mixed and mostly lacks clean ablations:
- **Gains reported:** NVIDIA 2021 (stage-2 XGB on 6 stage-1 models), Wantedly 2020 (stage-2 LGB beat stage 1 on every metric), :D 2024 (LGB stacker, +0.006 ensemble).
- **No gain or harmful:** NVIDIA 2020 (fine-tuned BERT OOF predictions added to XGB gave no improvement), KKBox 1st ("stacking ... and blending ... not working well" on time-sensitive data, so they used a fixed 0.4/0.6 average), Layer 6 2021 (blended, did not stack).

The successful cases share one thing: the stacker is trained on a later time window than the base models, or on a held-out set. They do not rely on random K-fold OOF over one window.

### Cited Findings
- **NVIDIA RecSys 2021 1st:**
  - Stage 1 is 3 XGB + 3 NN trained on the train weeks. Single best AP 0.319 (NN 2) and RCE 18.052 (XGB 1). Weighted-average ensemble AP 0.337, RCE 20.199.
  - Stage 2 is XGBoost trained on the **validation week**, the same period as test, with the 6 stage-1 predictions plus TE and count features from the validation set. Stage-1 models were "added one-by-one using a greedy approach", and "the best performing version is to leverage all six".
  - Stage-2 local CV is an 80/20 random split of the validation week: AP 0.372/0.373 per model, 0.377 ensemble. Final LB RCE 24.356.
  - Caveat: the stage-2 numbers also include new same-period data and features, so they are not a stack-vs-blend ablation.
  - Source: [NVIDIA 2021 paper](https://github.com/NVIDIA-Merlin/competitions/tree/main/RecSys2021_Challenge) (local: `03-recsys-challenges/2021-twitter/papers/1st-nvidia-gpu-boosted-trees-dnn.txt`, lines 130-250)
- **NVIDIA RecSys 2020 1st:** "we fine-tuned pre-trained DistilBERT ... extracted out-of-fold predictions for the complete training set resulting in a four dimensional feature. Unfortunately adding those out-of-fold predictions to our best model did not yield improvement." — local `03-recsys-challenges/2020-twitter/papers/1st-nvidia-gpu-accelerated-fe-training.txt` (from the [NVIDIA-Merlin repo](https://github.com/NVIDIA-Merlin/competitions/tree/main/RecSys2020_Challenge))
- **Wantedly 2020 3rd:**
  - Stage-2 LightGBM per target, using all four stage-1 OOF predictions plus "meta features": stage-1 OOF predictions aggregated by user id and by tweet id. Stage 2 beat stage 1 on every PR-AUC/RCE shown; exact deltas were not given.
  - They used the SAME folds for all targets, "because per-target folds leaked through target encoding / meta features".
  - More training data made validation WORSE, which they attributed to TE and meta-feature leakage.
  - Source: local `03-recsys-challenges/2020-twitter/writeups/3-wantedly-slides.md` ([slides](https://speakerdeck.com/hakubishin3/a-stacking-ensemble-model-for-prediction-of-multi-type-tweet-engagements-recsys-challenge-2020-3rd-place-solution))
- **KKBox WSDM 2018 1st (Bai et al.):** "Since the data is time-sensitive, stacking ensemble and blending ensemble is not working well". Final = 0.4·FDEN + 0.6·GBDT, private AUC 0.74787. Validation is the last 20% by time, with features for validation built only from the training part. — local `04-kaggle-ctr/kkbox-wsdm2018/papers/bai-fan-1st-field-aware-deep-embedding-gbdt.txt` (lines 145-155, 486-496, 670-680)
- **RecSys 2024 :D:** LightGBM stage-2 stacker over Transformer, LightGBM and CatBoost stage-1 predictions; ensemble +0.006 test AUC over the Transformer alone. The slides do not separate stacker vs averaging. — local `03-recsys-challenges/2024-ebnerd/writeups/1-team-D-kfujikawa-slides.md` ([slides](https://speakerdeck.com/kfujikawa/enhancing-news-recommendation-with-transformers-and-ensemble-learning))
- **Intel RecSys 2023 2nd:** embeddings from supervised GNNs (trained on is_installed) fed into GBDTs. This is in effect a supervised NN representation stacked into the GBDT. No gain figure was found. — [Intel repo](https://github.com/intel/recsys2023-intel-submission)
- Hive-internal (already logged): a logistic stacker was rejected (0.81495). LR stack measured +0.0005 for NN v0. — `research/similar-competitions-review.md`, `research/solutions-playbook.md`

### Inferences
- For us, an NN-score-as-XGB-feature is most likely to pay off when the NN carries structure the trees cannot build. The obvious candidate is a **learned bilinear/two-tower affinity on the 7+7 given embeddings**, s = Σ_ij u_iᵀ W_ij v_j (or a small MLP tower per side), fitted OOF on train folds.
  - The 49 fixed dots (+0.0061) are the special case W_ij = I. A learned W generalises them into one or a few supervised scalars.
  - This is the "MF/ALS score as GBDT feature" recipe (NVIDIA 2020, KKBox 8th latent factors +0.0013) adapted to given embeddings. Expected gain is unknown.
- A whole-NN prediction (TabM 0.839) as an XGB input is closer to the failure cases: NVIDIA 2020 (no gain) and KKBox (time-sensitive data). That NN already uses the same features as XGB, so stacking mostly learns a blend weight. The hive's Caruana blend already captures that.
- If stacking is tried, the NVIDIA 2021 scheme is the time-correct one: base models trained on hours [0, T), the stacker trained on [T, 72h) using base predictions. That costs stacker data, but matches test-time conditions exactly.

### Gaps
- No primary source gives a clean ablation of "NN score as GBDT feature" vs "blend of the same two models" on the same split. NVIDIA 2021 is confounded by new data, and Wantedly gives no deltas.

## Q5. NN-score-as-GBDT-feature in time-split settings: leakage traps and OOF schemes

### Takeaway
Three documented traps:
1. Random K-fold OOF predictions are better calibrated and more "in-distribution" on train rows than the base model's predictions on future test rows. The GBDT then over-trusts the score. KKBox 1st and NVIDIA 2020 saw no gain.
2. Using different folds for different OOF features leaks (Wantedly).
3. Entity-aggregated OOF predictions ("meta features") leak when the same entity spans folds (Wantedly: more data → worse validation).

The safe schemes are:
- (a) forward-in-time stacking (NVIDIA 2021: base on earlier period, stacker on later period);
- (b) "days < t" expanding construction for every history-derived feature (WBDC tree; KKBox 1st);
- (c) one shared fold assignment for every OOF artifact (Wantedly).

### Cited Findings
- Wantedly: same folds across all targets because per-target folds leaked through TE and meta features. Larger training sets made validation worse, "attributed to leakage through target encoding and meta features". — local `03-recsys-challenges/2020-twitter/writeups/3-wantedly-slides.md`
- KKBox 1st: "To mitigate information leakage from the future to the past, when the features for validation are generated, only the records in the training set is used." Stacking was rejected as "time-sensitive". — local `04-kaggle-ctr/kkbox-wsdm2018/papers/bai-fan-1st-field-aware-deep-embedding-gbdt.txt`
- WBDC tree: for each training day t only days < t are used for user/feed/author target statistics and for the user-history embedding means. Test uses all 14 days. — [juzstu repo](https://github.com/juzstu/WBDC2021_Tree_Solution)
- NVIDIA 2021: the stage-2 stacker was fit on a later period than the stage-1 models; "Stacking requires less data to calibrate the trained models". — local `03-recsys-challenges/2021-twitter/papers/1st-nvidia-gpu-boosted-trees-dnn.txt`
- NVIDIA 2020: the ALS dot-product gain shrank from validation to test ("improvement was lower on the test set"). That is a direct example of an embedding-score feature decaying across a time split. — local `03-recsys-challenges/2020-twitter/papers/1st-nvidia-gpu-accelerated-fe-training.txt`
- Layer 6 2021 cautions against training on test-period data "if the intended use is forward-in-time prediction". — local `03-recsys-challenges/2021-twitter/papers/3rd-layer6-user-engagement-dl-lm.txt`

### Inferences: concrete recipe list for our setting (ranked by fit; none verified on our data)

| # | Recipe | Winner precedent | Rule fit | Leak-free construction |
|---|---|---|---|---|
| R1 | **Item-side prototype affinity:** for each video and author in train, the mean user embedding (per space i) of positive watchers minus that of non-watchers. Feature = dot(row user_i, proto_video_i) and the author-level version, with a count-shrinkage weight. | Wantedly author vector = mean of engaged tweets; WBDC history-mean embeddings; FIRE'23 candidate·mean-history | ok: train-only, row-local application; works for unseen users. Fails for unseen videos (falls back to author, then null). | Out-of-fold within train using the same fold ids as XGB, or "hours < t". Prototypes for test are fit on all train. Watch the trap that train rows see fold-internal, same-period prototypes while test sees 0-72h → 72-150h drift. A forward check (fit on 0-48h, score 48-72h) should confirm. |
| R2 | **Learned bilinear / two-tower affinity score** on the 7×7 given embedding pairs (logistic or small MLP towers), as 1 to 7 OOF scalars | NVIDIA 2020 ALS dots (+1.3 PRAUC val, smaller on test); KKBox 8th latent factors +0.0013; Intel supervised GNN embeddings | ok: a small model fit on train, OOF for train rows | Same fold ids as XGB; refit on all train for test. Prefer a strong L2 or low rank so the OOF score is not over-confident. |
| R3 | **One GBDT per embedding-feature family, then blend** (vs piling all features into one XGB) | Intel RecSys 2023 2nd (3 GBDTs, each on a different embedding family) | ok | Standard CV; blend weights fit on OOF |
| R4 | **Forward-in-time stacking:** TabM/transformer trained on 0-T h, XGB stacker on T-72h with the NN score as a feature | NVIDIA 2021 1st | ok | Inherently time-correct; costs stacker training data |
| R5 | Random K-fold OOF NN score into XGB | Wantedly (gain), NVIDIA 2020 / KKBox (no gain) | ok but risky | Shared folds; the expected gain is roughly that of an LR blend |
| R6 | Cluster ids / SVD / raw dims / difference vectors | WBDC tree, NVIDIA 2020 (no gain), H&M 1st (no gain) | ok | Already tried: PCA +0.0001, k-means TE +0.00006, Hadamard negative. The literature agrees these are weak. Low priority. |

### Gaps
- No primary source measures an item-side "mean user embedding of watchers" prototype (R1) in a GBDT. It is an inferred adaptation of user-side history means.
- No source quantifies how much an OOF score's train/test calibration gap costs AUC in a GBDT. The only evidence is qualitative: KKBox, and NVIDIA 2020 val→test shrinkage.
