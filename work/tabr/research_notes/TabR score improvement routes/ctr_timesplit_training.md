# Training, input and temporal techniques for NN AUC on large, time-split, rare-positive CTR-like data (evidence for TabR)

Scope: what reliably moves NN ROC-AUC (or logloss) on time-split tabular or CTR data, with numbers, and what is cheap (<1 GPU-h on one H100/L4). Written 2026-11-25 by a Claude Code research sub-agent. Local copies of most papers are in `research/sources/` (INDEX.md). arXiv links are given for checking.

How to read the numbers:
- "% change" in TabReD and Cai & Ye is a relative change averaged over 8 datasets. Five of them are regression (RMSE), so it is not AUC points.
- The closest public analogue to our setting is TabReD **HomeCredit-Default**: time split, rare positives, ~700 features, ROC-AUC, XGB > NNs. HomeCredit AUC deltas are quoted wherever a source gives them.
- Hive context, used only to avoid re-proposals, comes from LOG.md: EMA .999 −0.00024 (nn-pipeline W3); pairwise/BPR aux, recency weights, corruption and bilinear are dead; an ODST + pairwise hinge + SWA port is dead; PBLD hidden 32 is −0.00010. `work/tabr/RESEARCH_DEEP.md` already covers retrieval-architecture ideas (past-only candidates, residual-on-XGB, periodic time embedding #5, bank refresh #14). This note focuses on training, input and temporal levers.

---

## Q1. Loss functions for AUC on imbalanced data (BCE vs focal vs AUC surrogates / pairwise)

### Takeaway
On large CTR-style data, AUC surrogates and pairwise terms add at most a few 1e-4 AUC over well-tuned BCE. The large reported gains (+0.025 to +0.04 AUC) come from small image and graph datasets trained for many epochs. The hive has already measured pairwise and hinge terms as neutral, so this lever is close to exhausted. Focal loss and label smoothing do not help AUC.

### Cited Findings
- LibAUC (KDD 2023), Table 2, AUROC, CE vs Focal vs AUC-M (PESG):
  - CIFAR10 at 1% positives: 0.687 / 0.678 / 0.712.
  - CheXpert: 0.853 / 0.879 / 0.890.
  - OGB-HIV at 1.76% positives: 0.765 / 0.758 / 0.805.
  - Setup: small image and graph data, 100 epochs (CIFAR/HIV) or 2 epochs (CheXpert). Focal was below CE on two of the three tasks. — [LibAUC, arXiv 2306.03065](https://arxiv.org/abs/2306.03065) (local: `research/sources/06-nn-methods/training/papers/libauc-library-2306.03065.txt`)
- The same paper's appendix says CE pretraining, then re-initialising the last layer and training with the AUC loss, "generally helps", shown on CheXpert and MovieLens. — [LibAUC, arXiv 2306.03065](https://arxiv.org/abs/2306.03065)
- Tencent KDD'24 "Understanding the Ranking Loss for Recommendation with Sparse User Feedback":
  - Mechanism: with sparse positives, BCE gives negatives small gradients, and an added RankNet term over in-batch positive-negative pairs fixes this.
  - Loss: L = α·BCE + (1−α)·RankNet.
  - Criteo with positives down-weighted to an effective 3.3% CTR: BCE AUC 0.81321 vs Combined-Pair 0.8139, about +0.0007.
  - The relative AUC lift grows from 0.020% to 0.095% as positives get sparser.
  - Online A/B: CTR +0.91% (WeChat Channels), GMV +0.55% to +1.08%.
  - No study of whether the gain survives a better optimizer or LR. — [arXiv 2403.14144](https://arxiv.org/html/2403.14144v2)
- Pointwise BCE stays dominant in CTR because pairwise and listwise outputs lose calibration. — [Sheng et al., arXiv 2208.06164](https://arxiv.org/pdf/2208.06164)
- Focal vs log loss on Criteo (TF4CTR): AUC moved only about ±0.0005 across base models (+0.0002 DualMLP/DCNv2, −0.0005 DeepFM). This comes from a search-engine summary of the table. I could not extract the PDF table myself, so treat it as **unverified**. — [TF4CTR, arXiv 2405.03167](https://arxiv.org/abs/2405.03167)
- RealMLP: "Label smoothing harms RealMLP for AUC". Stopping and best-epoch selection on cross-entropy beats stopping on classification error when the target is AUROC. — [RealMLP, arXiv 2407.04491](https://arxiv.org/abs/2407.04491) (local: `.../tabular-dl/papers/holzmuller2024-realmlp-better-by-default.txt`, Appendix B.5)
- In CTR work, an AUC change of about 0.001 is usually treated as practically significant. — [BARS-CTR / FuxiCTR, arXiv 2009.05794](https://arxiv.org/html/2009.05794v6)
- Hive measurements:
  - BCE + 0.3×BPR pairwise aux, then pairwise aux again: dead (nn-pipeline W2; LOG.md 2026-11-23 17:35).
  - CIBMTR ODST port: pairwise hinge vs BCE A−B = +0.00013 at SWA and −0.00019 at best epoch, i.e. "the loss makes no difference here" (LOG.md 2026-11-25 10:50). — [LOG.md](../../../../LOG.md)

### Inferences
- With ~5% positives and 1.15M fit rows, the gradient-starvation argument behind ranking losses is weak: the Tencent gain only became visible below roughly 3% effective CTR. That fits the hive's null results.
- The LibAUC gains come from a regime of small data, many epochs and heavy imbalance (1-2%) that is unlike ours. I found no published large-tabular or CTR result where AUC-M (PESG) beats tuned BCE by more than about 0.001.
- The one untested variant with a stated mechanism is LibAUC's recipe: **CE-trained TabR, then a short AUC-M (PESG) fine-tune of the head only**. This is a different mechanism from adding a pairwise aux term, and it costs under 0.2 GPU-h. Expected gain is ≤ +0.0003 [estimate]. It is a low-priority probe.

### Gaps
- No primary source found for AUC-M / LibAUC on a >1M-row CTR or tabular dataset.
- The TF4CTR focal-loss table could not be read directly.

---

## Q2. Temporal generalisation for NNs on time-split tabular / CTR data

### Takeaway
The robust temporal levers are:
- data freshness (train on, or retrieve from, the most recent labelled rows);
- ensembling.

Generic shift-robustness methods have not moved AUC on time-split tabular data:
- DFR (fine-tune on the latest train rows), DeepCORAL, invariant learning and continual learning: zero.
- Feature-shuffle augmentation and long training: negative.
- Retrieval models (TabR, ModernNCA): lose more under temporal shift than parametric MLPs.

Learned time conditioning gives sizeable average gains for plain MLPs, but:
- the gains are small or not significant for strong models (TabM, MLP-PLR);
- they are inconsistent on HomeCredit-type AUC data;
- they need a usable time input at test time.

### Cited Findings
- **TabReD**, Fig. 1, average % change over MLP on 8 time-split datasets vs the older random-split benchmark:
  - XGBoost +0.91% (vs +2.21%).
  - MLP-PLR +0.61% (vs +1.68%).
  - MLP ensemble +0.67%; MLP-PLR ensemble +1.28% (vs +2.47%).
  - "MLP aug." (cutmix-like augmentation + long training) −1.48% (vs +1.34%); "MLP aug. rec." −1.98%.
  - ModernNCA −1.05%; **TabR −2.78% (vs +1.34% on random splits)**.
  - Their stated hypothesis: retrieval assumes train objects are useful neighbours for test objects, and gradual temporal shift violates that. Noisy, multicollinear features also hurt neighbour selection. — [TabReD, arXiv 2406.19380](https://arxiv.org/abs/2406.19380) (local: `.../tabular-dl/papers/tabred-2406.19380.txt`)
- **TabReD HomeCredit AUC** (Table 3):
  - MLP 0.8545; MLP-PLR 0.8568; MLP-PLR ens. 0.8585; TabR (no numeric embeddings) 0.8501; ModernNCA 0.8531.
  - MLP aug. 0.8449; MLP aug. rec. 0.7453; DCNv2 0.8466; FT-T 0.8571. — [TabReD, arXiv 2406.19380](https://arxiv.org/abs/2406.19380)
- **TabReD shift-robustness appendix (A.3)**, AUC on Homesite / Ecom / HomeCredit:
  - MLP 0.9500 / 0.6015 / 0.8545.
  - DeepCORAL (timestamps bucketed into domains) 0.9498 / 0.6004 / 0.8549.
  - **DFR (fine-tune the MLP representation on the latest train instances)** 0.9499 / 0.6013 / 0.8545.
  - "Both DFR and DeepCORAL do not improve upon the MLP baseline." — [TabReD, arXiv 2406.19380](https://arxiv.org/abs/2406.19380)
- TabReD §5.4: XGBoost's lead over MLPs **shrinks** on time-based test splits compared with random splits, and seed variance is larger on time splits. — [TabReD, arXiv 2406.19380](https://arxiv.org/abs/2406.19380)
- **Wild-Time** (NeurIPS 2022, 13 methods across continual, invariant, self-supervised and ensemble learning): there is about a 20% average ID→OOD drop, and no method is consistently more robust than plain ERM. — [Wild-Time, arXiv 2211.14238](https://arxiv.org/abs/2211.14238)
- **Cai & Ye (ICML 2025), "Understanding the Limits of Deep Tabular Methods with Temporal Shift"** — [arXiv 2502.20260](https://arxiv.org/html/2502.20260v2)
  - Training protocol: shrinking the **training lag** (train data adjacent to test) and reducing validation bias improves TabReD averages:
    - average +2.18% over the original split;
    - MLP-PLR +0.75%, TabR +2.20%, ModernNCA +2.49%, TabM +1.25%, XGBoost +2.06%;
    - lag reduction alone averages about +1.62%.
  - Caveat on the AUC analogue: on **HomeCredit** the proposed split *lowered* AUC (Table 7, original → proposed):
    - MLP-PLR 0.8448 → 0.8166;
    - TabR 0.8442 → 0.8342.
    - The authors flag HomeCredit's severe class imbalance.
  - The gains are driven by the regression datasets.
  - Temporal embedding, Table 2, average % change:
    - raw timestamp as a numeric feature −0.39% (MLP −0.70%);
    - PLR on time +0.25%;
    - **Fourier-series time embedding +0.54% average, but MLP +1.31%, MLP-PLR +0.01%, ModernNCA +0.30%**.
- **Cai & Ye (NeurIPS 2025), "Feature-aware Modulation for Learning from Temporal Tabular Data"**: — [arXiv 2512.03678](https://arxiv.org/html/2512.03678v1)
  - Mechanism: a temporal embedding ψ(t) drives per-feature scale γ, shift β and Yeo-Johnson power λ, applied as x̃ = γ·YJ(x; λ) + β (FiLM plus a learned skew correction) at the input, representation and/or logit.
  - Gains:
    - MLP +2.09% average (input-only +1.83%, output-only +1.02%);
    - TabM average rank 7.25 → 3.50;
    - TabM HomeCredit AUC 0.8290 → 0.8457.
  - Caveats:
    - The TabM HomeCredit baseline here (0.8290) is far below TabM under the original TabReD protocol (0.8599–0.8607 in the TabM paper), so part of the "gain" may be recovering protocol losses.
    - MLP-PLR fell on Homesite (0.9596 → 0.9591) and Ecom (0.6185 → 0.6133).
    - TabM static vs modulated is **not significant (Nemenyi p = 0.063)**.
    - "Concatenating temporal embeddings does not yield significant gains."
    - The excerpt does not say how test-time timestamps beyond the training range are encoded.
- **Recency sample weighting (Temporal Importance Factor)** on chronological 8:1:1 Avazu: — [TIF, arXiv 2311.16878](https://ar5iv.labs.arxiv.org/html/2311.16878)
  - DNN AUC 0.7462 → 0.7479 (linear, +0.0017) and → 0.7489 (exponential, +0.0027).
  - FinalMLP 0.7480 → 0.7506 / 0.7511.
  - On the authors' 9-day industrial dataset the gains shrink to +0.0006 (DNN) and +0.0005 (FinalMLP).
  - Anti-TIF (weighting old rows more) costs −0.0018.
- **Data freshness (Facebook ads)**: normalized entropy degrades steadily as the gap between training day and test day grows. Daily instead of weekly retraining improves NE by about 1%. — [He et al. 2014, ADKDD, DOI 10.1145/2648584.2648589](https://doi.org/10.1145/2648584.2648589) (local: `research/sources/04-kaggle-ctr/_background/papers/he2014-facebook-gbdt-lr-practical-lessons.txt`)
- **TabR can absorb new labelled data without retraining** by adding it to the candidate set ("online updates", shown on the 3M-row Weather dataset). The authors call this preliminary. — [TabR, arXiv 2307.14338](https://arxiv.org/abs/2307.14338) (local: `.../tabular-dl/papers/gorishniy2023-tabr-retrieval.txt`, §5.2)
- **Fine-tuning on the most test-like recent data, as done by a winner**: Synerise (RecSys Challenge 2021, 2nd place) trained 2 epochs on the training set, then **fine-tuned 3 epochs on the released validation set**, which was sampled from the same time distribution as test. — [Synerise RecSys 2021, arXiv 2109.12985](https://arxiv.org/abs/2109.12985) (local: `research/sources/03-recsys-challenges/2021-twitter/papers/2nd-synerise-fast-neural-model.txt`)
- **Online learning in Kaggle Jane Street 2024** (secondary, **unverified**): a research note quotes one top write-up as online updates +0.008 CV vs ensembling +0.0007. This needs test-period labels, which our competition does not provide. — [research note](https://vankyle00.github.io/trading-models/docs/concepts/02-jane-street-key-concepts.html)

### Inferences
- **Freshness is the one temporal lever with consistent evidence**: Facebook NE, Cai & Ye lag reduction, Synerise fine-tuning, and TabR online updates.
  - For a fixed 72-h train window and a test that runs 0–78 h past it, the cheapest version is to fill TabR's candidate bank with all labelled rows, including V2's [1.15M, N), when predicting test. This needs no retraining.
  - V2 cannot score this directly. A proxy can: train on [0, 0.9M), evaluate on V2 with a bank of [0, 0.9M) vs [0, 1.15M). This measures the value of a 250k-row fresher bank. (Same as RESEARCH_DEEP #14, with the proxy spelled out.)
- **Re-training on the latest window is not reliably positive**:
  - DFR = 0 on all three TabReD AUC sets;
  - the hive's recency fine-tune and half-life weighting gave +0.00056 on one proxy, unstable;
  - TIF's industrial-scale gain is +0.0005.
  - Expect ≤ +0.0005 with high variance. Do not re-run this without a new mechanism.
- **TabR is structurally the most shift-exposed leg** (TabReD −2.78% vs MLP). Most of the expected upside is in:
  - candidate selection or recency handling (RESEARCH_DEEP #1/#6);
  - the levers in Q3/Q4 (embeddings, optimizer, seeds).
  Generic shift-robustness methods are not where the upside is.
- **Time conditioning (Fourier time embedding / modulation)** pays off for weak MLPs and is near zero for models that already embed numerics (MLP-PLR +0.01%).
  - Our TabR already sees hour of day through PLE. A periodic hour-of-day embedding is therefore expected to add about 0.
  - Modulation keyed on hour of day (γ, β per feature as a function of a 24-h Fourier embedding) is the only variant with a non-trivial mechanism. Expected ≤ +0.0005 [estimate], 1 run.
  - A trend term is risky: test extends up to 78 h past the last training timestamp, beyond the training range.

### Gaps
- Whether test rows carry an absolute timestamp, or only hour of day, decides whether trend or absolute-time modulation is even possible. Check discussion 759717 in `research/sources/00-sharechat-kaggle/`.
- The full Cai & Ye tables for TabM and XGB on HomeCredit under each protocol were truncated in my fetch. Per-dataset modulation gains for TabR were not retrieved.
- No source isolates "bank refresh without retraining" with numeric AUC on a classification task.

---

## Q3. Input-side evidence: numeric embeddings, pretrained-vector handling, feature selection

### Takeaway
Numeric embeddings (PLR, PLE, PBLD) are the best-replicated input gain under time splits, worth about +0.003–0.005 AUC on HomeCredit for MLP and TabR. The hive already has PLE/bins, so this lever is largely spent. For pretrained vectors, naive concatenation can hurt and explicit similarity or interaction terms help; the hive's +0.006 from embedding crosses agrees. Feature selection matters more for MLP-like and retrieval models than for trees, but I found no clean AUC number for time-split CTR.

### Cited Findings
- **TabM paper, Table 20, TabReD HomeCredit AUC (single model → 5-seed ensemble):**
  - MLP 0.8538 → 0.8566.
  - MLP‡ (= MLP-PLR) 0.8572 → 0.8590; MLP† (piecewise-linear embeddings) 0.8568 → 0.8614.
  - **TabR 0.8501 → 0.8548; TabR‡ (periodic embeddings) 0.8547.**
  - MNCA 0.8531 → 0.8569; MNCA‡ 0.8544 → 0.8606.
  - TabM 0.8599 → 0.8607.
  - XGBoost 0.8670 → 0.8674; LightGBM 0.8664.
  - So periodic embeddings add +0.0046 to TabR and +0.0034 to MLP on this time-split set, and GBDT still leads the best NN by about 0.006. — [TabM, arXiv 2410.24210](https://arxiv.org/abs/2410.24210) (local: `.../tabular-dl/papers/gorishniy2024-tabm.txt`)
- TabReD: "numerical feature embeddings … maintain their utility in the new evaluation scenario"; MLP-PLR is +0.61% over MLP on TabReD. — [TabReD, arXiv 2406.19380](https://arxiv.org/abs/2406.19380)
- **RealMLP / RealTabR-D input recipe**:
  - robust scaling + smooth clipping instead of a quantile transform;
  - PBLD numeric embeddings;
  - a learnable per-feature **scaling layer** (soft feature selection) with a ~96× effective learning rate;
  - Adam β2 = 0.95.
  - Applied to TabR, these "bring considerable improvements over … TabR-S-D". I did not extract numbers for the AUC-only setting. — [RealMLP, arXiv 2407.04491](https://arxiv.org/abs/2407.04491) (local, Appendix "RealTabR-D Details")
- **Fourier numeric encoding by a winner**: Synerise (RecSys 2021, 2nd) encoded every numeric feature as sin/cos at 8 power-of-2 scales (16-d) "to sidestep the necessity of explicit normalization". No ablation number is given. — [Synerise RecSys 2021, arXiv 2109.12985](https://arxiv.org/abs/2109.12985) (local, §4.3)
- **Quantile binning by a winner**: Layer 6 (RecSys 2023 ShareChat, 1st) fed quantile-binned numerics to a transformer. — [Layer 6, DOI 10.1145/3626221.3627285](https://doi.org/10.1145/3626221.3627285) (local: `research/sources/01-recsys2023-sharechat/recsys2023/papers/01-layer6-robust-user-engagement-transformers.txt`)
- **Pretrained multimodal embeddings, frozen and concatenated** (WWW 2025 EReL@MIR multimodal CTR, 1st place):
  - DIN AUC 0.9326 → 0.8577 when PCA-reduced frozen BERT+CLIP vectors were appended.
  - DIN w/ Dice 0.9366 → 0.8829.
  - Their full model with Transformer + DCNv2 went 0.9729 → 0.9776.
  - The paper's prose and table disagree for one ablation row. — [arXiv 2505.03543](https://arxiv.org/html/2505.03543v1)
- **Frozen vs fine-tuned pretrained encoders in CTR**: a Taobao benchmark found end-to-end trainable multimodal encoders *underperforming* a frozen-encoder baseline, with the gap widening as more of the encoder is trainable (GAUC). — [arXiv 2608.24091](https://arxiv.org/pdf/2608.24091) (via search summary, not fetched)
- **Uninformative features**: MLP-like nets are much less robust to uninformative features than trees. Removing them narrows the GBDT–MLP gap, and adding them widens it. The stated mechanism is the rotation invariance of MLP learning. — [Grinsztajn et al., arXiv 2207.08815](https://arxiv.org/abs/2207.08815) (local, Finding 2)
- **Deep Lasso** (input-gradient Lasso for deep tabular models) selects features that give significantly better downstream NN performance than earlier methods when data has corrupted or second-order features. I did not retrieve numbers. — [Cherepanova et al., NeurIPS 2023, arXiv 2311.05877](https://arxiv.org/abs/2311.05877)
- ShareChat's own work on learned per-ID embedding dimension masks cut embedding dimensions by about 40–50% with no significant AUC loss. This is ID-embedding specific. — [arXiv 2510.15308](https://arxiv.org/abs/2510.15308) (local: `research/sources/01-recsys2023-sharechat/sharechat-papers/papers/2510.15308-dimension-mask-layer-embedding-efficiency.txt`)

### Inferences
- The hive's NN legs already have bins/PLE and embedding crosses, so the big input wins in the literature are already banked. Remaining input-side ideas:
  - **RealMLP-style learnable per-feature scaling layer before TabR's encoder**: a soft feature selection that also changes the retrieval key's metric. Cheap, 1–2 runs. Fits TabReD's hypothesis that noisy features hurt neighbour selection. Expected +0.0002–0.0008 [estimate]. Overlaps RESEARCH_DEEP #8 (key-only feature selection) but is a differentiable variant.
  - **Pretrained 32-d vectors**: per-vector L2 or LayerNorm before projection, plus a small learned projection per embedding block, is the standard handling. Evidence that it moves AUC is indirect: frozen beats end-to-end; raw concatenation can hurt; explicit similarity terms help. Treat it as low priority unless the vectors currently enter TabR's key unnormalised.
- Do not spend more on bins/k/PLE variants. Hive PBLD hidden 32 gave −0.00010, consistent with saturation.

### Gaps
- No numeric ablation found of frozen pretrained vectors with a learned projection vs normalisation vs raw, on a CTR task with AUC.
- No time-split CTR study reports the AUC effect of dropping drifting features for NNs. The hive's own drift checks found no test-specific shift.

---

## Q4. Regularisation and averaging: SWA / EMA / checkpoint averaging, mixup / cutmix, dropout schedules, optimizer

### Takeaway
On time-split tabular data:
- **Seed ensembling is the most reliable gain.** On HomeCredit, 5 seeds add +0.0028 (MLP) and +0.0047 (TabR) to a single model.
- **Weight averaging (EMA/SWA)** gives small, inconsistent gains for advanced MLP models (≤ +0.001).
- **Augmentation-based recipes** (mixup/cutmix-like, SSL) are negative on TabReD.
- **New in 2026:** Muon beat AdamW on 55 of 85 dataset×architecture pairs, adding about +0.0035 AUC on HomeCredit for two of the five model variants and slightly hurting two others.

### Cited Findings
- **Seed ensembles (5 seeds), TabReD HomeCredit AUC**:
  - MLP +0.0028; TabR +0.0047; MNCA‡ +0.0062; MLP† +0.0046.
  - TabM +0.0008 (TabM already ensembles internally); XGBoost +0.0004.
  - "Ensembles also bring consistent performance improvements" on TabReD; MLP-PLR ens. has the best average rank, 2.4. — [TabM, arXiv 2410.24210](https://arxiv.org/abs/2410.24210); [TabReD, arXiv 2406.19380](https://arxiv.org/abs/2406.19380)
- **Optimizer benchmark (Gorishniy, Rubachev et al., 2026)**: 15 optimizers on 17 datasets, including all 8 TabReD datasets with temporal splits. — [arXiv 2604.15297](https://arxiv.org/html/2604.15297v2)
  - Muon vs AdamW: plain MLP +0.32% (W/T/L 12/3/2); across 5 architectures W/T/L 55/25/5.
  - **HomeCredit AUC, AdamW → Muon**:
    - plain MLP 0.8548 → 0.8541;
    - second MLP block (likely piecewise-linear embeddings) 0.8587 → **0.8621**;
    - TabM-packed 0.8560 → 0.8567;
    - TabM (first block) 0.8596 → 0.8592;
    - TabM (second block) 0.8609 → **0.8645**.
  - Homesite: TabM 0.9626 → 0.9645.
  - Tuning cost relative to AdamW is roughly 2.3–3× for MLPs. The column mapping was inferred by the summariser.
  - I could not confirm from the fetched text which parameters Muon was applied to.
- **EMA of weights (same benchmark)**: average +0.27% over AdamW.
  - Plain MLP +0.66% (12/4/1); MLP with PLE embeddings +0.30% (8/6/3); TabM variants +0.04% to +0.26% (TabM-packed +0.08%).
  - HomeCredit: MLP 0.8548 → 0.8567, MLP (second block) 0.8587 → 0.8593, TabM 0.8609 → 0.8618 / 0.8596 → 0.8592.
  - The paper calls EMA "less consistent" for advanced models. EMA decay was tuned in [0.9, 0.999]. — [arXiv 2604.15297](https://arxiv.org/html/2604.15297v2)
- **Schedule-free AdamW** beats AdamW on more than half the datasets in the same benchmark, but no aggregate number was extracted. — [arXiv 2604.15297](https://arxiv.org/html/2604.15297v2)
- **Augmentation / long-training recipes**:
  - TabReD "MLP aug." (cut-mix-like augmentation + long training) −1.48% and "MLP aug. rec." −1.98% vs MLP on TabReD; both are positive on the older benchmark.
  - HomeCredit: 0.8449 and 0.7453 vs MLP 0.8545.
  - The authors suspect long training memorises hard train examples that do not transfer across time. — [TabReD, arXiv 2406.19380](https://arxiv.org/abs/2406.19380)
- **SSL contrastive on the RecSys 2023 ShareChat data** (Layer 6, 1st place), logloss:
  - LightGBM 0.3615, XGBoost 0.3582, supervised transformer 0.3471, supervised + augmentation 0.3448, **joint supervised + contrastive 0.3297**.
  - Feature-corruption augmentation was the strongest single operator.
  - The supervised-only model overfit after epoch 3.
  - The hive measured −0.00044 for this on our data. — [Layer 6, DOI 10.1145/3626221.3627285](https://doi.org/10.1145/3626221.3627285)
- **RealMLP cumulative ablation** (random-split benchmarks):
  - Gains come from robust scale + smooth clip, "last best epoch" selection, a coslog4 LR schedule, Adam β2 = 0.95, a scaling layer, PBLD embeddings, and dropout and weight-decay values (p = 0.15, wd = 0.02) on a flat_cos schedule.
  - Label smoothing helps accuracy but **harms AUC**. — [RealMLP, arXiv 2407.04491](https://arxiv.org/abs/2407.04491)
- EMA of weights generally improves generalisation, calibration and prediction consistency. This comes from non-tabular deep learning. — [Morales-Brotons et al., TMLR 2024, arXiv 2411.18704](https://arxiv.org/abs/2411.18704)
- Hive measurements:
  - EMA .999 −0.00024 (nn-pipeline W3);
  - snapshot / config bags within ±0.0002 once ≥4 seeds are averaged;
  - "variance (seeds) is the largest remaining lever" (LOG.md 2026-11-23 22:55);
  - SWA in the HCT-ODST port: dead. — [LOG.md](../../../../LOG.md)

### Inferences
- **Seeds are the safest TabR gain.** TabR's single-seed variance on TabReD is high (Sberbank ±0.0323 RMSE; HomeCredit ±0.0027 AUC). Bagging 3–5 TabR seeds should give about +0.0005–0.0015 solo AUC [estimate]. It adds less to the blend, because the NN legs already correlate 0.98–0.99.
- **Muon is the one untried optimizer-level mechanism** with time-split AUC evidence. Plan:
  - Apply Muon to TabR's hidden 2-D matrices (encoder/predictor MLP blocks, the attention K/V projections) and keep AdamW for embeddings, PLE/bins, biases, norms and the output head. This is the usual Muon split; it is an assumption here, because the paper's scope was not confirmed.
  - Sweep only the Muon LR, about 3 values.
  - Expected −0.0005 to +0.0035, centre about +0.0005 [estimate], 2–4 runs under 1 GPU-h.
- **EMA retry needs a mechanism.** The hive's .999 is likely too slow for few-epoch runs on 1.15M rows with large batches; the benchmark tuned decay in [0.9, 0.999]. A retry should tie decay to steps per epoch (for example 0.99–0.995) or use an average of the last k epochs. Expected ≤ +0.0005, and only worth a single run.
- Skip mixup/cutmix, SSL and long schedules. TabReD, the hive's SSL result and the "more epochs overfits" observation all point the same way.

### Gaps
- No TabR-specific EMA, SWA or Muon results anywhere.
- The Muon parameter partition and momentum used in arXiv 2604.15297 were not visible in the fetched HTML.
- No published dropout-schedule result on time-split AUC data beyond RealMLP's random-split ablation.

---

## Q5. Kaggle / RecSys Challenge winning NN recipes on CTR-like data

### Takeaway
Winning NN recipes on CTR-like data move the score through:
- strong input encodings (quantile bins, Fourier numerics);
- fitting on the most recent data (final refit on all labelled days, or fine-tuning on the test-like period);
- seed ensembles.

Two levers stand out:
- SSL regularisation for high-capacity transformers. It was large on RecSys 2023 but did not transfer to our data.
- GBDT-to-NN distillation, which brought an NN up to GBDT level in Amex. It is untried in the hive, and its legality needs checking.

Loss-function tricks are absent from the winning recipes.

### Cited Findings
- **RecSys Challenge 2023 (ShareChat/Moj ads), 1st, Layer 6**:
  - Recipe: transformer over quantile-binned features; joint supervised + contrastive objective; validation on the last train day.
  - Selection: hyperparameters chosen on the **5-seed ensemble's** validation logloss.
  - Final models re-trained on the full 21 days.
  - Logloss: supervised 0.3471 → joint 0.3297; XGB 0.3582.
  - Margin over 2nd place: 2.5% relative NCE. — [Layer 6, DOI 10.1145/3626221.3627285](https://doi.org/10.1145/3626221.3627285); [local overview](../../../../research/sources/01-recsys2023-sharechat/recsys2023/writeups/00-challenge-overview-and-leaderboard.md)
- **RecSys 2021 (Twitter), 2nd, Synerise**:
  - Inputs: Fourier-encoded numerics, plus an MLP with leaky ReLU and batch norm.
  - Optimizer: AdamW, lr 1e-4, wd 0.01, batch 256, linear LR decay.
  - Schedule: 2 epochs on train, then 3 epochs of fine-tuning on the validation set drawn from the test period. — local: `research/sources/03-recsys-challenges/2021-twitter/papers/2nd-synerise-fast-neural-model.txt`
- **RecSys 2021, 1st, NVIDIA**:
  - A stacked ensemble of 5 XGBoost models and 3 NNs; multiple seeds per model improved each type.
  - The weighted-average ensemble beat every single model.
  - Stacking was presented as an alternative to retraining or continuous training on new data. — local: `research/sources/03-recsys-challenges/2021-twitter/papers/1st-nvidia-gpu-boosted-trees-dnn.txt`
- **Kaggle Amex Default (2022), 14th, Deotte: LightGBM → transformer knowledge distillation**:
  - Method: soft labels from LGBM OOF, 4 cosine cycles, then hard-label fine-tuning.
  - Distillation allowed a deeper transformer (4 layers + GRU).
  - Results: NN CV 0.798 / LB 0.799 vs LGBM 0.799 / 0.799; 50/50 blend 0.800 / 0.801.
  - He also distilled on test rows, which is banned for us; distilling on train-only OOF is the legal variant.
  - This is the hive's secondary note from a Kaggle write-up mirror; the topic ID was not verified. — local: `research/sources/05-anon-tabular/amex-default-prediction/writeups/14-deotte-transformer-distillation.md`
- **Kaggle Amex, 1st**: LightGBM (DART) plus NN (GRU over statements + MLP over aggregates) in a weighted probability blend. The best single model was about 0.799. — local: `research/sources/05-anon-tabular/amex-default-prediction/writeups/1-daishu-jxzly.md`
- **BARS / FuxiCTR**: under consistent tuning, CTR model differences on Criteo and Avazu are small, about 0.001 AUC, and many claimed architecture gains do not reproduce. — [BARS, arXiv 2205.09626](https://arxiv.org/abs/2205.09626); [FuxiCTR, arXiv 2009.05794](https://arxiv.org/abs/2009.05794)
- **Jane Street 2024**: online learning (+0.008 CV) dominated ensembling (+0.0007) in one top write-up. This is **unverified secondary** and depends on test-period labels, which we do not have. — [research note](https://vankyle00.github.io/trading-models/docs/concepts/02-jane-street-key-concepts.html)
- **Hive legality context**: LOG.md (2026-11-23, solutions playbook) records that "teacher distillation" (thread 760657, about using request_id only in training) and test pseudo-labels stay banned under the row-independence note. — [LOG.md](../../../../LOG.md)

### Inferences
- **Final refit on all labelled rows** (train + V2) is the winners' universal move: Layer 6 used all 21 days, Synerise fine-tuned on the test-like period, NVIDIA stacked models instead of retraining. For TabR there is a cheaper form: refresh the candidate bank. A full refit needs Siddhant's OK under the hive rules.
- **XGB → TabR distillation** is the highest-upside untried training lever in this list. Recipe:
  - target = mix of hard labels and XGB soft probabilities, e.g. BCE(y) + λ·BCE(p_xgb);
  - soft labels for fit rows must come from out-of-fold XGB predictions inside [0, 1.15M);
  - no test rows; no request_id.
  - Expected: solo up to ~+0.002 (Amex: NN reached GBDT parity) [estimate].
  - Risks: blend gain may be smaller, because it raises correlation with XGB. The hive's "strength over decorrelation" rule accepts that. Leakage risk if OOF folds are random on time-ordered data.
  - **Confirm legality first**: it is train-only and row-independent, but the hive's "teacher distillation" ban needs re-reading to confirm it covers only request_id teachers.
- Architecture swaps are not where winners got their gains on this kind of data; BARS shows ≤0.001 between tuned CTR architectures.

### Gaps
- Primary Kaggle URLs for the Amex distillation post and the Jane Street online-learning gains were not verified.
- No public 2024–2026 ShareChat Kaggle NN write-up with ablations was found beyond those in `research/sources/00-sharechat-kaggle/`.

---

## Objective: ranked, numeric shortlist of cheap techniques for TabR (≤1 GPU-h each, V2 single-change tests)

### Takeaway
Ranked by expected V2 AUC gain × evidence quality ÷ cost, after excluding everything the hive has already tried:
1. Seed bagging.
2. Candidate-bank freshness.
3. Muon optimizer.
4. XGB → TabR distillation (legality check first).
5. Learnable per-feature scaling layer.
6. Hour-of-day feature modulation.
7. EMA with a short horizon.

Everything else has evidence ≤0 or is already dead in the hive.

### Cited Findings
| # | Technique (new mechanism vs hive) | Best external evidence (numbers) | Cost | Expected TabR V2 Δ (my estimate) |
|---|---|---|---|---|
| 1 | Seed bagging (3–5 seeds) | HomeCredit TabR 0.8501 → 0.8548 (+0.0047), MLP +0.0028 ([TabM T20](https://arxiv.org/abs/2410.24210)); hive: seeds are the largest lever | n × one run | +0.0005 to +0.0015 solo; smaller in blend |
| 2 | Candidate bank includes the freshest labelled rows at test time (no retrain), validated with a [0, 0.9M) vs [0, 1.15M) bank proxy | TabR online updates ([§5.2](https://arxiv.org/abs/2307.14338)); lag reduction +1.62% avg ([Cai & Ye](https://arxiv.org/html/2502.20260v2)); daily vs weekly NE −1% ([He 2014](https://doi.org/10.1145/2648584.2648589)) | ~0 (inference) | proxy-measurable; plausibly +0.0005 to +0.002 for test |
| 3 | Muon on hidden matrices, AdamW elsewhere | HomeCredit +0.0034 (MLP-emb), +0.0036 (TabM), but −0.0007 / −0.0004 on two variants; W/T/L 55/25/5 ([2604.15297](https://arxiv.org/html/2604.15297v2)) | 3–4 runs (LR sweep) | −0.0005 to +0.0035, centre ≈ +0.0005 |
| 4 | XGB → TabR distillation (OOF soft labels, train rows only) | Amex: NN 0.798 ≈ LGBM 0.799, blend +0.001 CV / +0.002 LB ([local note](../../../../research/sources/05-anon-tabular/amex-default-prediction/writeups/14-deotte-transformer-distillation.md)) | XGB OOF (CPU) + 1–2 runs | 0 to +0.002 solo; legality check first |
| 5 | Learnable per-feature scaling layer (RealMLP-style, high LR) before the encoder/key | RealTabR-D "considerable improvements" over TabR-S-D ([RealMLP](https://arxiv.org/abs/2407.04491)); MLPs are sensitive to uninformative features ([Grinsztajn](https://arxiv.org/abs/2207.08815)) | 1–2 runs | +0.0002 to +0.0008 |
| 6 | Feature-aware modulation keyed on a 24-h Fourier of hour of day (γ, β per feature; Yeo-Johnson optional) | MLP +2.09% avg, TabM rank 7.25 → 3.5 but p = 0.063, MLP-PLR mixed ([2512.03678](https://arxiv.org/html/2512.03678v1)) | 1–2 runs | 0 to +0.0005 |
| 7 | EMA with decay tied to steps (0.99–0.995) or last-k-epoch average | EMA +0.27% avg, HomeCredit +0.0006 to +0.0019, inconsistent for advanced models ([2604.15297](https://arxiv.org/html/2604.15297v2)); hive .999 = −0.00024 | 1 run (free at inference) | −0.0002 to +0.0005 |
| 8 | Head-only AUC-M (PESG) fine-tune after CE training | LibAUC +0.025 to +0.04 on small image/graph data ([2306.03065](https://arxiv.org/abs/2306.03065)); CTR pairwise only +0.0007 at 3.3% CTR ([2403.14144](https://arxiv.org/html/2403.14144v2)) | <0.2 GPU-h | ≤ +0.0003 |
| – | **Skip / dead**: focal, label smoothing, pairwise/BPR aux, mixup/cutmix/feature-shuffle, SSL contrastive, long schedules, DFR / latest-window fine-tune, DeepCORAL, raw-timestamp feature, more PLE/bin tuning | TabReD aug. −1.48% / −1.98%; DFR / CORAL = 0 on HomeCredit; raw time −0.39%; label smoothing harms AUC; hive nulls | – | ≤ 0 |
| – | **Banned**: test-time adaptation (uses test statistics), online learning on test, pseudo-labels, test rows as distillation inputs | competition rules (CONTEXT.md / LOG.md) | – | – |

### Inferences
- Items 1, 2 and 7 change only how predictions are formed or averaged. They are nearly free, and they compound with any architecture change from RESEARCH_DEEP.md.
- Items 3 and 4 are the two new mechanisms with the largest published AUC effects on time-split or CTR-like data. Each needs a careful single-change V2 test against the TabR champion, per the +0.0003 adoption rule.
- On HomeCredit, GBDT still leads the best NN by about 0.006 AUC ([TabM T20](https://arxiv.org/abs/2410.24210)), and our XGB leads by about 0.0007–0.0013. No literature technique reliably closes such a gap for retrieval models on time-split data. Realistic expectations are +0.001–0.002 solo TabR AUC from stacking 1 + 3 + 4, and less in the blend.

### Gaps
- None of the expected-Δ values in the table were measured on our data; they are my extrapolations from the cited magnitudes.
- Item 2's test-time benefit cannot be measured on V2 directly. Only the proxy is measurable.
- Item 4's legality is not settled.
