# Improving TabR for the ShareChat Watch-Prediction Task: What's Left, What Works, and When to Stop

**Bottom line:** With items 1–3 already done (V2 0.83932, and C23 at 0.83959), the evidence says TabR will not become a top leg or earn real blend weight tonight. Two changes are still worth one CPU run each because they are cheap and grounded in the papers: (a) a strictly paper-faithful retrieval module, and (b) for the final test predictions, using the *entire* train set (fit + validation rows, the most recent ~13h) as the retrieval bank. After that, apply a hard stop rule. The ceiling is set by this data: 95% of evaluation users are cold, same-user neighbours are only 0.03%, and the pretrained tower dot-products already carry most of the signal. It is not set by the implementation. Every published remedy for temporal shift in retrieval models is worth tenths of a percent, and the team's own retrieval-to-pool experiments are negative 12 out of 12 times.

## TL;DR

- **Do two things, then stop.** (1) Implement the exact TabR retrieval module: key-only negative squared-L2 similarity with no scaling, value = W_Y(y_i) + T(k − k_i), m=96, context dropout, LayerNorm before W_K. (2) At inference, retrieve from all 1.537M train rows, not only the 1.15M fit rows. The paper reports that adding candidates without retraining works, and Cai & Ye (ICML 2025) found that removing the train→test lag gave ModernNCA +2.19% on TabReD, more than MLP-PLR (+1.58%) or TabM (+1.07%), "indicating the importance of no-lag candidates for retrieval-based methods". Expect roughly +0.000 to +0.001 solo AUC and probably still about zero Caruana weight.
- **Screen on CPU by subsampling *queries*, never the bank.** Train on 150k–300k time-stratified query rows, retrieve from the full 1.15M fit bank (past-only), evaluate on the full V2 validation window with paired bootstrap. Promote only if the 20-leg pool's OOF AUC rises by at least +0.0002 with weight ≥0.03 in both validation halves.
- **TabR is not a realistic top leg here.** TabReD (ICLR 2025) found retrieval models (TabR, ModernNCA) underperform MLP-PLR and GBDT on time-split industrial data, and the TabR paper's own "XGBoost + retrieval" got worse (avg rank 1.9→2.5). Your logit correlation of 0.98–0.986 and zero pool weight are what that literature predicts. Retrieval over train rows with train labels is defensible as "statistics fitted on train" if the bank is train-only, retrieval is strictly past and row-wise, and nothing is keyed on request_id.

## Key Findings

**1. TabR's gains come from three ingredients, and the value-module correction is weak for classification.** In the TabR paper's incremental design (Table 2), vanilla attention (Step-0) and adding labels (Step-1) perform at MLP level. The jump comes at Step-2, which removes queries (key-only) and switches to L2 distance; for example, California RMSE goes 0.489→0.418 and Weather 1.906→1.804. The authors state that removing any one of context labels, key-only representation or L2 distance drops performance back to MLP level (Appendix A.3, Table 9). Step-3 (value = W_Y(y_i) + T(k − k_i)) helps regression clearly. On binary classification it is small and mixed: Adult 0.858→0.863, Higgs 0.720→0.722, Covertype 0.972→0.975, Otto 0.813→0.810. The authors write that for classification they "tested similar hypotheses but did not obtain any interesting results" about the correction term.\[1\] Implication: the "real TabR" value module (item 4) is worth doing for fidelity, but expect noise-level gains on a binary AUC task.

**2. Your train/test neighbour mismatch is the failure mode the TabR authors warned about.** TabR's Appendix B says retrieval during training "should simulate retrieval during deployment", that for time series "TabR must be allowed to retrieve only from the past", and that retrieving from "related objects" (e.g., same-query rows) during training can be "unfair".\[1\] Your diagnostic (49% future neighbours for training queries vs 0% for validation queries) is exactly this. Your past-only fix is the right one. It gave only +0.00009 because the leak was not the binding constraint.

**3. TabReD shows retrieval models lose their edge on time-split, feature-rich data.** In TabReD (Rubachev et al., ICLR 2025), TabR averages rank 6.0 ± 2.2 and ModernNCA 5.6 ± 1.6, behind XGBoost (2.9), MLP-PLR (3.8) and MLP-PLR ensembles (2.4).\[2\] On HomeCredit Default (AUC), TabR scores 0.8501 vs XGBoost 0.8670. The authors (§5.3) give two reasons: "multicollinearity and presence of noisy features… might affect neighbors selection", and "retrieval-based models rely on an assumption that train objects (used in retrieval) are useful for predicting test instances. This can be violated by the presence of gradual temporal shift." Your data has both: 624 masked columns and a 310-dim region with effective dimension ~22. TabR's one notable success there is Weather, where its RMSE of 1.4666 is second only to LightGBM (1.4625) and ahead of XGBoost (1.4671). Weather has natural geographic neighbours. Your cold-user setting has no equivalent.

**4. The documented remedy for temporal shift is "no lag", and it applies to your final refit.** Cai & Ye ("Understanding the Limits of Deep Tabular Methods with Temporal Shift", ICML 2025) isolate training lag and validation bias. Removing the gap between training data and test time improved results on average by 1.62%. Retrieval benefited most: ModernNCA gained 2.19%, versus +1.58% for MLP-PLR and +1.07% for TabM, "indicating the importance of no-lag candidates for retrieval-based methods". Their learnable Fourier temporal embedding added +0.30% for ModernNCA and +1.31% for MLP, and +0.52% for TabR itself (HomeCredit AUC 0.8342→0.8426, Table 12). For you, the actionable version is: **the test-time bank must include the last ~13h of train (the V2 validation rows)**, because test covers the next ~78h and the most recent labelled impressions are the most relevant neighbours. The TabR paper also shows that candidates can be added without retraining (Section 5.2, "online updates" on 3M-row Weather).\[1\]

**5. ModernNCA's stochastic neighbourhood sampling is regularisation, not a fix for temporal mismatch.** ModernNCA (Ye et al., ICLR 2025) samples a random subset of the training set as candidates for each mini-batch and uses the full set at inference.\[3\]\[4\]\[5\] Sampling 30–50% did better than 100%, and the sampling rate was tuned in [0.05, 0.6]. It also uses PLR(lite) embeddings, BatchNorm, plain (not squared) Euclidean distance, and direct soft-NN label averaging with no value MLP.\[4\] SNS does nothing about past/future structure. On TabReD, ModernNCA is "closer to the MLP baseline on average" (rank 5.6 ± 1.6 vs MLP's 5.0 ± 1.8) but still does not beat it. As a cheap diversity variant it is reasonable. As a fix it is not.

**6. Retrieval-as-features for GBDT has a poor record.** TabR's Appendix A.5 fed XGBoost the average features and labels of the 96 nearest neighbours. Average rank went from 1.9 to 2.5 (worse), and "we tried to vary the number of neighbors but did not achieve any significant improvements".\[1\] Your kNN-as-feature result (−0.004) matches. The CTR retrieval literature (RIM, KDD 2021; RAT, WWW 2024; SIM; UBR4CTR) reports gains mainly from retrieving a *user's own history* or rows sharing sparse IDs.\[6\]\[7\]\[8\]\[9\]\[10\]\[11\]\[12\] That works because users recur. With 95% unseen users and 0.03% same-user neighbours, that mechanism is mostly unavailable to you.

**7. On CPU, exact brute-force retrieval with per-batch key refresh is infeasible at 1.15M rows; a context freeze plus faiss HNSW is the practical recipe.** The TabR paper took more than 18 hours to train one model on the 3M-row Weather data on GPU. Freezing contexts after 1 epoch cut that to 3h15m (sevenfold) with RMSE 1.325 vs 1.315.\[1\] Freezing contexts on a randomly initialised model (CF-0) is clearly worse (1.387).\[1\] Faiss's own "Indexing 1M vectors" benchmark (SIFT1M, 128-D, 20 threads, batch mode) reports HNSW-Flat at 0.020 ms/query (R@1 0.9492) at efSearch 32 and 0.033 ms/query (R@1 0.9779) at efSearch 64. It also warns that "running with a single thread is about 10x slower and providing queries one by one is another 2-3x slower".

## Details

### (a) Ranked list of TabR improvements not yet tried

| Rank | Change | Mechanism | Evidence | Expected solo gain (V2) | CPU cost at 100k–300k queries, 1.15M bank | Compliance note |
|---|---|---|---|---|---|---|
| 1 | **Final bank = all 1.537M train rows (fit + val), past-only relative to each test row** | Removes the 13h lag for the 78h test horizon | Cai & Ye: no-lag +1.62% avg, +2.19% ModernNCA; TabR §5.2 online candidate updates\[13\] | Not measurable on V2 by construction. Simulate it inside V2 (see protocol) | Rebuild index once: minutes | Train labels only; fine |
| 2 | **Paper-faithful retrieval module** (exact eq. 5; spec in section b) | Key-only negative squared L2, label embedding plus key-difference correction | TabR Table 2 Steps 2–4; Table 9 ablation | +0.0000 to +0.0010 | Same as current | No change |
| 3 | **Context freeze after 1 epoch (CF-1) + faiss HNSW** | Makes faithful TabR trainable on CPU with a full bank | TabR Table 6/12: CF-1 vs full on Higgs 0.718 vs 0.719; 7× speedup on 3M rows\[1\] | −0.0005 to 0 (speed enabler) | ~1–3 min per neighbour-mining pass with 8–16 threads | None |
| 4 | **Train on query subsample, retrieve from full bank** | Bank size, not the number of training queries, drives quality (your 0.826 vs 0.835–0.837) | TabR Fig. 6: models trained on 1–16% of Weather improve steadily as unseen data is added to candidates\[1\] | Recovers most of the full-run quality | Linear in queries | None |
| 5 | **Context size sweep m ∈ {32, 96, 192}** | Softmax picks the effective context; larger m smooths 5%-positive labels | m=96 is the paper default; ablated in their appendix\[14\]\[15\] | ±0.0005 | Linear in m | None |
| 6 | **Learnable Fourier time embedding** (hour-of-day, day phase + trend) on top of your gap embedding | Lets the model condition on time phase across the 72h→78h horizon | Cai & Ye: +0.30% ModernNCA, +1.31% MLP (Table 2), +0.52% TabR (Table 12, HomeCredit AUC 0.8342→0.8426); a fixed year-to-second time decomposition hurt (−0.32% ModernNCA, −0.70% MLP) | 0 to +0.0005 | Negligible | Timestamp is a row feature; allowed if not request-derived |
| 7 | **Seed bagging 6–10 seeds, logit average** | Variance reduction | Your +0.001 from 2→6 seeds; TabR paper reports 5-model ensembles\[1\] | +0.0005 to +0.001 solo; ~0 pool weight change | Linear in seeds | Mean of logits/probabilities is allowed; rank averaging is banned |
| 8 | **ModernNCA variant** (SNS 30–50%, PLR, BN, soft-NN head) as a separate leg | Different inductive bias (no value MLP), may decorrelate slightly | ModernNCA Fig. 3; TabReD shows it near MLP\[4\]\[16\] | Below TabR solo; small diversity | Cheaper than TabR | Same bank rules |
| 9 | **Distil retrieval into a row-local MLP** | Removes test-time retrieval and compliance questions | No direct evidence on this task | Likely ≤ TabR | One extra MLP fit | Cleanest compliance story |
| 10 | **Label-free neighbour aggregates (features only, no labels) into XGB** | Gives GBDT density/local-mean features | TabR A.5 (with labels) hurt; your kNN feature −0.004 | Likely ≤0 | One kNN pass | Fine |

Items 9–10 are listed for completeness. Given the evidence, I would not spend tonight on them.

**Implementation notes for ranks 1–4:**

- **Past-only bank with a full bank on CPU.** Sort fit rows by timestamp. For each training query at time t, eligible candidates are rows with timestamp strictly < t. That also excludes every row from the same request, because a request shares one timestamp. A single faiss index cannot filter by time cheaply, so build an HNSW index over all 1.15M keys, search k' = 4·m, drop hits with timestamp ≥ t, and keep the first m. Validation and test queries need no filter, because every bank row is earlier. For the earliest few hours of train, where the past is small, either drop those queries from training or let them have short contexts with masked softmax entries.
- **Self-exclusion as in the reference code.** A third-party port that mirrors the official logic prepends the batch's own keys to the candidate set, searches `context_size + 1` neighbours, sets the distance of any hit equal to the query's own index to `inf`, and drops the last column after sorting.\[17\] In the official training loop, batch indices are removed from the candidate indices and re-added inside `forward`. These official-loop details come from recall of the code, not a fetched copy, so verify them in `bin/tabr.py`. With past-only retrieval, the self-match problem disappears automatically, since a row's own timestamp is not strictly earlier.
- **Key refresh on CPU.** The official model re-encodes all candidates and rebuilds an exact `IndexFlatL2` (CPU) or `GpuIndexFlatL2` (CUDA) on every forward pass under `no_grad`.\[17\]\[18\] The official environment pins `faiss-gpu=1.7.2`.\[19\] A `memory_efficient` mode recomputes keys for only the retrieved neighbours with gradients, and `candidate_encoding_batch_size` chunks the candidate encoding.\[17\] In pytabkit's port, setting the chunk size requires `memory_efficient=True`.\[20\]\[21\] On CPU, use this schedule: train epoch 1 with neighbours mined from keys refreshed every N≈200 steps; after epoch 1, freeze contexts (CF-1); keep gradients flowing through the query key k and through the neighbour keys recomputed for the m retrieved rows (memory-efficient mode). Encoding a batch of 512 queries × 96 neighbours means about 49k encoder passes per step, so keep the encoder light (N_E = 0 or 1, d_main 128–192).
- **Bank swap for the submission.** After training on fit rows, re-encode all 1.537M train rows with the trained encoder, rebuild the index, and predict test. This is the paper's "online update" and needs no retraining.\[1\] Inside V2 you can only approximate it, by measuring how much the V2 score drops when the bank is truncated 13h earlier. That drop is an estimate of what the refreshed bank gains on test.

### (b) Paper-faithful TabR retrieval module (what to implement)

Notation: x̃ ∈ R^d is the encoder output for the query, and x̃_i for candidates. The same encoder E is shared.

1. **Encoder E.** Input module (your TabM piecewise-linear encoding, 32 quantile bins per feature, fitted on train only), then Linear(→ d), then N_E residual Blocks. Block = LayerNorm → Linear → ReLU → Dropout → Linear, with LayerNorm omitted in the first block of E. TabR-S uses N_E = 0, N_P = 1.\[1\] The tuned TabR space is N_E ∈ {0,1}, N_P ∈ {1,2}, d ∈ [96, 384].\[1\]\[22\]
2. **Mixer normalisation.** If N_E > 0, apply one shared LayerNorm to x̃ and all x̃_i before W_K.\[1\]
3. **Keys.** k = W_K(x̃), k_i = W_K(x̃_i), where W_K is a plain d×d linear layer. There are no separate query projections (W_Q ≡ W_K).\[1\]
4. **Similarity.** S = −‖k − k_i‖², **unscaled** (no d^−1/2), computed as −‖k‖² + 2k·k_iᵀ − ‖k_i‖².\[1\]
5. **Top-m.** m = 96 over the candidate set.\[14\] The query is **not** included in its own context, and candidates are I_train (in your case, past-only fit rows).\[1\]
6. **Weights.** α = softmax(S over the m retrieved), then Dropout(α) with "context dropout".\[1\] The TabR-S default is 0.389; the tuned range is [0, 0.6].\[23\]\[24\]
7. **Values.** V_i = W_Y(y_i) + T(k − k_i).\[4\] For binary classification W_Y is nn.Embedding(2, d), and T(·) = Linear(d → d_block) → ReLU → Dropout(dropout0) → Linear(d_block → d, bias=False).\[1\]\[25\] The TabR-S defaults are d_block = 2d (d_multiplier 2.0) and dropout0 ≈ 0.389.\[23\]
8. **Aggregate and residual.** context = Σ α_i V_i, then x = x̃ + context.\[17\]
9. **Predictor P.** N_P residual Blocks, then head = LayerNorm → ReLU → Linear(d → 1 logit), trained with BCE.\[17\]
10. **Training recipe.** AdamW, no LR schedule, no augmentation, patience 16.\[1\] The TabR-S default config is d = 265, lr = 3.12e-4, weight decay = 1.23e-6, both dropouts ≈ 0.389. The tuning space is lr ∈ LogUniform[3e-5, 1e-3] and wd ∈ {0, LogUniform[1e-6, 1e-4]}.\[15\]\[24\] Batch size in the paper is 1024 for its ~300k–400k-row datasets.\[1\]

What this replaces in the "Muse" port: the port attends over (neighbour embedding + label embedding). The paper's value has no neighbour-embedding term at all; only the label embedding plus T of the key *difference*. Step-1 of the paper, which uses W_Y(y_i) + W_V(x̃_i) with dot-product similarity, was no better than MLP.\[1\]

### (c) CPU screening protocol and promotion criteria

Bank size dominates TabR quality (your 0.826 at 150k vs 0.835–0.837). Your XGB sample-to-full rank transfer was weak (Spearman 0.55). So **never subsample the bank, only the queries**:

1. **Fixed bank.** All 1.15M fit rows, keys re-encoded by the model being screened, past-only filter for training queries.
2. **Query sample.** 150k–300k training queries drawn uniformly across the 59h window, stratified by hour so the time distribution is preserved. Do not take the most recent rows only: that inflates the lag signal and biases the comparison.
3. **Evaluation.** The full V2 validation window (~387k rows, ~19k positives). Do not subsample it; AUC differences of 0.0005 cannot be resolved on 100k rows. Compare variants with a **paired bootstrap** on identical rows (1,000 resamples). Run 2 seeds per arm and require the mean delta to exceed both the bootstrap 95% interval half-width and the seed-to-seed spread.
4. **Second criterion (pool test).** Re-run Caruana on the 20-leg pool with the candidate added, in two forward-in-time halves of V2 (first 6.5h, last 6.5h). Promote to a full run only if **both halves** show pool AUC +0.0002 or better and the candidate's weight is ≥0.03. Solo AUC gains below +0.001 at logit correlation ≥0.98 almost never pass this test, which is your C23 story (+0.00027 solo, weight 0.04→0).
5. **Lag simulation.** Score the screened model on V2 with the bank truncated at 59h−13h versus the full 59h bank. The difference estimates what the final-bank refresh (rank 1) buys on test.
6. **Budget.** On a 16-thread CPU with HNSW (M=32, efSearch 64), mining 96-NN for 300k queries against 1.15M keys at d≈128 should take a few minutes. That is an extrapolation from faiss's 1M benchmark, so measure it. Each epoch of encoder forward and backward over 300k queries × 96 neighbours dominates the cost. Use CF-1 so neighbours are mined once after epoch 1.

### (d) Honest assessment and stop rule

- **Ceiling evidence.** Solo V2 is 0.83959 at best, against XGB 0.84100 and TabM 0.84076–0.84109. Logit correlation is 0.98–0.986. Caruana weight is 0 in the full pool. kNN correction of the pool was negative in 12/12 forward-in-time settings, and kNN-as-feature was −0.004. The literature agrees: retrieval underperforms on time-split industrial data (TabReD), retrieval-augmented GBDT does not help (TabR A.5), and CTR retrieval gains depend on returning users, which you mostly lack.\[1\]\[16\]\[26\]
- **What could still move the needle.** Only the no-lag bank for test (rank 1). It affects only the TabR leg and cannot be validated directly, so its benefit to the *blend* is speculative.
- **Stop rule for tonight.** Allow one faithful-module run (rank 2 + rank 3, 300k queries, 2 seeds). If it does not beat 0.83959 by ≥0.0005 solo **and** reach Caruana weight ≥0.03 in both validation halves, stop all TabR work. Keep the existing tabr2/C23 leg out of the final blend, or at its current tiny weight, with the bank refreshed to all train rows, and spend the remaining hours on submission hygiene for the compliant blend (best public 0.83609). Never let TabR experiments run within ~3 hours of the 23:59 IST close.

### (e) Compliance checklist for retrieval models

- **Bank contents.** Train rows and train labels only. No validation-from-test, no test rows, no pseudo-labels. Test queries never retrieve other test rows, and the index is built before test is touched.
- **Row independence.** Each test prediction depends only on that row's features plus fixed train-fitted artefacts (encoder weights, quantile bins, the train key index). No test statistics: PLE bins and normalisers are fitted on train, BatchNorm/LayerNorm runs in eval mode, and batch composition cannot change outputs. Check this by predicting test in two different shuffles and asserting identical outputs.
- **No request_id use anywhere.** It is not a feature, a key, a grouping, or a filter. Past-only retrieval (timestamp strictly earlier) excludes same-request rows during training without referencing request_id, because a request shares one timestamp. Same-user neighbours (0.03%) are allowed as ordinary train rows. If you add an explicit same-user filter, base it on user_id, not request_id.
- **No request-feature teachers.** Neither the encoder, nor any distillation target, nor any offset model may be trained with request-size or position features.
- **Ensembling.** Average probabilities or logits across seeds and legs. Do not rank- or percentile-average.
- **Documentation for the reviewer.** State that TabR is a parametric network plus a nonparametric lookup into the *training set* with *training labels*.\[27\] This is the same class of operation as k-NN or train-fitted target encoding, which the rules allow as "statistics fitted on train". Document the bank (row IDs, timestamp range), the past-only rule, the self-exclusion rule, and the absence of any request_id dependency. The TabR authors themselves list legal and business checks on using real training objects at prediction time as a practical consideration (Appendix B).\[1\] Treat this as an open interpretation question for the host rather than settled, and if the host is reachable before the deadline, ask.

## Recommendations

1. **Now (≤2h CPU):** implement the exact module from section (b) with CF-1 and HNSW, and screen with the protocol in (c): 300k queries, full fit bank, 2 seeds.
2. **If it passes both criteria:** run 6 seeds with the fit bank, then predict test with the bank swapped to all 1.537M train rows. Submit the blend with TabR at its Caruana weight.
3. **If it fails (most likely):** freeze TabR, drop it from the final blend or keep it at weight ≤0.04, and put the remaining hours into the compliant GBDT/TabM blend and compliance documentation.
4. **For the agent instruction "research more retrieval papers":** what is worth reading is already summarised above (TabR, TabReD, Cai & Ye, ModernNCA, LoCalPFN, RIM, RAT, SIM, UBR4CTR). None offers a same-day mechanism for cold-user, single-impression rows. Stop literature search.

## Caveats

- The expected-gain numbers are my extrapolations from benchmark averages to your setting, not measurements.
- The code-level details of the official `bin/tabr.py` (self-exclusion, candidate-index handling, memory-efficient key recomputation) come from a third-party port and from recall of the repository, because the repository could not be fetched directly. Verify them in the source before relying on them.
- The CPU faiss timing figures come from faiss's published 1M-vector SIFT benchmark at 128 dimensions;\[28\] your d and thread count will differ.
- The compliance reading of "retrieval = statistics fitted on train" is an interpretation; the competition text quoted to me does not address retrieval explicitly.

## Sources

1. [TabR: Tabular Deep Learning Meets Nearest Neighbors in 2023](https://arxiv.org/pdf/2307.14338)
2. [TABRED: ANALYZING PITFALLS AND FILLING THE GAPS ...](https://proceedings.iclr.cc/paper_files/paper/2025/file/571799482291411607c54984153190b0-Paper-Conference.pdf)
3. [Recent Advancements in Tabular Deep Learning](https://seunghan96.github.io/assets/pdf/tab_dl.pdf)
4. <https://arxiv.org/html/2407.03257>
5. [Modern Neural Networks for Small Tabular Datasets: The New Default for Field-Scale Digital Soil Mapping?](https://arxiv.org/pdf/2508.09888)
6. [RAT: Retrieval-Augmented Transformer for Click-Through Rate Prediction](https://arxiv.org/html/2404.02249v1)
7. [\[2404.02249\] RAT: Retrieval-Augmented Transformer for Click-Through Rate Prediction](https://arxiv.org/abs/2404.02249)
8. [User Behavior Retrieval for Click-Through Rate Prediction](https://arxiv.org/html/2005.14171.pdf)
9. [Retrieval-Oriented Knowledge for Click-Through Rate Prediction](https://arxiv.org/pdf/2404.18304)
10. [Retrieval & Interaction Machine for Tabular Data Prediction \[Quick Review\]](https://liner.com/review/retrieval-interaction-machine-for-tabular-data-prediction)
11. [Search-based User Interest Modeling with Lifelong Sequential Behavior Data for Click-Through Rate Prediction](https://arxiv.org/html/2006.05639.pdf)
12. [RAT: Retrieval-Augmented Transformer for Click-Through Rate Prediction](https://arxiv.org/pdf/2404.02249)
13. <https://arxiv.org/pdf/2502.20260>
14. [TabR: Unlocking the Power of Retrieval-Augmented Tabular Deep Learning](https://arxiv.org/html/2307.14338v1)
15. [Published as a conference paper at ICLR 2024 TABR: TABULAR DEEP LEARNING MEETS](https://proceedings.iclr.cc/paper_files/paper/2024/file/4ef594af0d9a519db8fb292452c461fa-Paper-Conference.pdf)
16. <https://arxiv.org/pdf/2406.19380>
17. [tabr\_orig. # SAINT training for 12M x 355 tabular…](https://medium.com/@statsguysalim/saint-claude-5ce7ac3107a0)
18. [Enhancement: Add a TabR-style kNN embedding encoder to NODE · Issue #113 · Bayer-Group/MotherML · GitHub](https://github.com/Bayer-Group/MotherML/issues/113)
19. [tabular-dl-tabr/environment-simple.yaml at main · yandex-research/tabular-dl-tabr · GitHub](https://github.com/yandex-research/tabular-dl-tabr/blob/main/environment-simple.yaml)
20. [Raise a clear ValueError when candidate\_encoding\_batch\_size is set without memory\_efficient by gopain185 · Pull Request #44 · dholzmueller/pytabkit · GitHub](https://github.com/dholzmueller/pytabkit/pull/44)
21. [pytabkit/README.md at main · dholzmueller/pytabkit · GitHub](https://github.com/dholzmueller/pytabkit/blob/main/README.md)
22. [TABR: TABULAR DEEP LEARNING MEETS NEAREST NEIGHBORS IN 2023 Yury Gorishniy∗†](https://arxiv.org/pdf/2307.14338v2)
23. [(PDF) Better by default: Strong pre-tuned MLPs and boosted trees on tabular data](https://www.researchgate.net/publication/392195125_Better_by_default_Strong_pre-tuned_MLPs_and_boosted_trees_on_tabular_data)
24. [Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data](https://proceedings.neurips.cc/paper_files/paper/2024/file/2ee1c87245956e3eaa71aaba5f5753eb-Paper-Conference.pdf)
25. [perf: element-wise loop sweep - neural networks (04) by ooples · Pull Request #2479 · ooples/AiDotNet · GitHub](https://github.com/ooples/AiDotNet/pull/2479)
26. [TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning Benchmarks \[Quick Review\]](https://liner.com/review/tabred-analyzing-pitfalls-and-filling-the-gaps-in-tabular-deep)
27. [huggingface.co](https://huggingface.co/datasets/ICLR2024/ICLR2024-papers/viewer/default/train?p=18)
28. [Indexing 1M vectors · facebookresearch/faiss Wiki · GitHub](https://github.com/facebookresearch/faiss/wiki/Indexing-1M-vectors)
