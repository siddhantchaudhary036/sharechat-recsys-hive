# Making TabR add value to an equal-weight probability-mean ensemble of strong, highly correlated models

Context: binary watch prediction, ROC-AUC, ~5% positives. Final blend = equal-weight probability mean of ~19-22 legs (solo V2 AUC 0.8397-0.8411, pairwise logit corr 0.97-0.995). TabR solo 0.8393-0.8396, logit corr 0.98-0.996 to the other legs. No weight search (Caruana banned), no cross-row rank averaging; per-model calibration only on train/validation rows.

Notation used below: d' = binormal separation (mean gap / within-class SD); AUC = Phi(d'/sqrt(2)) under the equal-variance binormal model. r = within-class correlation of logits. "eN" = N x 1e-5 AUC.

---

## Q1. Theory: under equal weights, what accuracy/correlation condition must a new member meet to raise the ensemble?

### Takeaway
Every exact decomposition (ambiguity, bias-variance-covariance, bias-variance-diversity) says the same thing: a new member helps only if the part of its signal that is NOT already in the ensemble is positive and large enough for the weight it receives. For AUC under a binormal model this becomes a usable rule: **adding member k with a small weight helps iff d'_k / d'_ens > corr(k, ensemble mean)** (within-class correlation), and at the fixed equal weight 1/(M+1) it helps iff its optimal weight would be more than about half of 1/(M+1). With the hive's numbers (M=20 legs, pairwise r about 0.985), a TabR at 0.8395 must have within-class logit correlation below about 0.982 to the legs to help at all; at r=0.98 the gain is about +0.00002, at r=0.97 about +0.00013.

### Cited Findings
- Ambiguity decomposition (Krogh & Vedelsby), stated as Theorem 1 of Wood et al.: the squared loss of the averaged ensemble (q_bar - y)^2 equals the average member loss minus the ambiguity, the mean of (q_i - q_bar)^2. — [Wood et al., JMLR 2023 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2301.03962)
- Bias-variance-diversity decomposition: expected ensemble loss = average bias + average variance - diversity, with diversity = E_D[(1/m) sum_i (q_i - q_bar)^2]; the paper frames this as a "bias/variance/diversity trade-off": more diversity lowers risk only "given a fixed bias and variance". — [Wood et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2301.03962); [JMLR page](https://jmlr.org/papers/v24/23-0041.html)
- In Wood et al.'s cross-entropy experiment, smaller networks had higher diversity but higher average bias and variance, and the larger (stronger, less diverse) networks won overall. — [Wood et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2301.03962)
- For bagged regression trees, as ensemble size grows, average bias and variance stay constant and "the improvement is determined entirely by diversity". — [Wood et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2301.03962)
- For 0/1 loss, Wood et al. prove (Theorem 10) that the gap between average member risk and ensemble risk "is necessarily dependent on the label", and the diversity-effect "can potentially take negative values" (ensemble worse than average member). — [Wood et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2301.03962)
- Ortega, Cabañas & Masegosa (AISTATS 2022) give PAC-Bayes bounds: ensemble loss <= alpha x (average member loss - diversity), alpha = 1 for squared and cross-entropy, 4 for 0/1. For cross-entropy, diversity is the variance across members of the true-class probability, normalised by the members' maximum probability. Their Corollary 5: the ensemble beats a given single model roughly when diversity exceeds (average member loss - that model's loss). — [Ortega et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2110.13786); [PMLR page](https://proceedings.mlr.press/v151/ortega22a.html)
- AUC-specific: under (multivariate) normality the best linear combination of markers for AUC is Fisher's discriminant (Su & Liu 1993), as summarised in later biomarker-combination work; with equal covariance matrices it coincides with the likelihood-ratio combination. — [PMC5823017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5823017); [PMC4180010](https://pmc.ncbi.nlm.nih.gov/articles/PMC4180010) (Su & Liu original not retrieved; result taken from these secondary descriptions)
- Binormal AUC closed form: AUC = Phi(a / sqrt(1 + b^2)); for the equal-variance case AUC = Phi(d'/sqrt(2)). — [Prudence when assuming normality (ar5iv)](https://ar5iv.labs.arxiv.org/html/1907.12852); [arXiv 2303.16417](https://arxiv.org/pdf/2303.16417)
- Sabroso-Lasa et al. (2026) derive the maximum combined AUC as a function of inter-marker correlation under multivariate normality: adding a discriminative marker does not always improve AUC; positive correlation between markers is the least favourable case; negative correlation is best, most so when the markers are equally strong. (Abstract-level only; no numeric examples retrieved.) — [arXiv 2606.02062](https://arxiv.org/abs/2606.02062)

### Inferences
- **Derived AUC rule (my derivation, binormal, equal within-class covariance; check before relying on it).** Let S be the current equal-weight ensemble score with separation D = d'_ens, and x the standardised new member with separation d_k and within-class correlation r_E with S. For the mix (1-w)S + w x, d/dw of d' at w=0 is (d_k - D r_E)/s. So:
  - Marginal rule: **adding k with a small weight helps iff d_k > D x r_E**, equivalently iff the residual of k after regressing out the ensemble score (within class) still separates the classes (residual AUC > 0.5).
  - Finite weight: gain(w) is approximately a w - b w^2, positive iff w < 2 w*. So **at equal weight, adding k helps iff its LDA-optimal weight w* > about 1/(2(M+1))**, which is about 0.024 for M=20.
  - Corr with the ensemble mean is higher than pairwise corr: r_E = r / sqrt(rho + (1-rho)/M). With rho=0.985 and M=20, pairwise r=0.98 gives r_E of about 0.987.
- **Worked numbers (my binormal computation: M=20 legs each at AUC 0.8404, pairwise within-class rho=0.985, so the ensemble is at 0.84214).** Change in ensemble AUC from adding one member at equal weight 1/21:

  | New member solo AUC | r=0.95 | r=0.97 | r=0.975 | r=0.98 | r=0.985 | r=0.99 | break-even r |
  |---|---|---|---|---|---|---|---|
  | 0.8390 | +33e | +10.5e | +4.9e | -0.6e | -6.2e | -11.8e | 0.980 |
  | 0.8395 (TabR) | +35e | +12.9e | +7.3e | +1.7e | -3.8e | -9.4e | 0.982 |
  | 0.8404 (mean leg) | +40e | +17.1e | +11.6e | +6.0e | +0.4e | -5.1e | 0.986 |
  | 0.8411 (best leg) | +43e | +20.5e | +14.9e | +9.3e | +3.8e | -1.8e | 0.989 |

  (e = 1e-5 AUC.) The TabR row at r=0.98 (+0.00002) matches the order of magnitude of the hive's recent "blend +0.00002" outcomes (e.g. the lr-offset commit 8afdcb8 in git history).
- **Exchange rate (same model, TabR at r about 0.975-0.98):** 0.005 lower within-class correlation is worth about +5.6e of ensemble AUC; 0.0005 lower solo AUC costs about 2.4e. So 0.005 of correlation is worth roughly 0.001 of solo AUC. This is a model-based guide only. In practice, past decorrelated variants lost far more than 0.001 solo, which is why the hive rule (strength over decorrelation) has held. Among variants of EQUAL solo strength, prefer the lower within-class correlation.
- **Squared-loss analogue (my derivation from the ambiguity / bias-variance-covariance form).** With E = ensemble MSE, e_k = member MSE, c = E[(f_bar - y)(f_k - y)], adding k at weight 1/(M+1) lowers MSE iff e_k + 2Mc < (2M+1)E, i.e. for large M **error-correlation x sqrt(e_k/E) < 1 + (E - e_k)/(2ME)**. Same message: a member slightly weaker than the ensemble needs error correlation clearly below 1.
- Diminishing returns: the variance of the mean of M equicorrelated members is sigma^2 (rho + (1-rho)/M) (elementary identity). At rho=0.985 the "independent" part is only 1.5% of member variance, and going from M=20 to 21 removes about 0.0036% of it. A copy-like new member adds essentially nothing; only its non-shared signal matters.
- The relevant correlation is WITHIN-CLASS (mostly within negatives at 5% prevalence). Pooled logit correlation over all rows is inflated by the between-class shift. With d' about 1.4 and 5% positives, the between-class variance is about 0.093 of the within-class variance, so a within-class r of 0.98 shows up as a pooled r of about 0.982. Measure r on negatives only, or separately per class.

### Gaps
- Ueda & Nakano (1996) and Brown et al. (2005, JMLR "Managing diversity in regression ensembles") were not fetched this session. The bias-variance-covariance form E[(f_bar - y)^2] = bias_bar^2 + var_bar/M + (1 - 1/M) covar_bar is standard, but it is not cited to a retrieved primary source here.
- No published AUC-specific condition for adding the (M+1)-th member to an equal-weight mean of M scorers was found. The binormal rule above is my derivation; real logits on this data are not binormal and the two classes need not share a covariance.
- Sabroso-Lasa et al.: numeric surfaces were not retrieved.

---

## Q2. Empirical: effect of adding models to large equal-weight blends; duplicating strong families vs adding diverse weaker ones

### Takeaway
Gains from extra members fall off fast once members are highly correlated. Large gains come only from members that were trained very differently (different data, objective or architecture), and such members can help even when much weaker, but only in low-correlation regimes far from ours. AutoML and benchmark evidence says weight-optimised AUC ensembles end up sparse (about 6 non-zero members) and that unconstrained weight optimisation overfits for ROC-AUC. That supports equal weights over search, and implies that under equal weights the only weighting lever is how many members each family contributes.

### Cited Findings
- Gontijo-Lopes, Dauphin & Cubuk (ICLR 2022), ImageNet, each model ensembled with a ResNet-50 (76.2%; the intro says 76.5%). Error inconsistency, then ensemble accuracy:
  - re-init (same recipe): 0.085, 77.31%
  - ViT-B/16 (other architecture): 0.147, 78.85%
  - CLIP-S (other dataset): 0.169, 80.42%
  - ALIGN zero-shot (75.5% solo): 0.230, 83.42%
  - CLIP-L zero-shot: 0.214, 83.22%
  - Hyperparameter variants of ResNet-50: 76.7-77.5%

  Error inconsistency rises with training-method divergence (reinit < hyperparameters < architecture < framework < dataset). — [Gontijo-Lopes et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2110.12899); [arXiv abstract](https://arxiv.org/abs/2110.12899)
- Same paper: weaker models help only when "different enough". ResNet-50 (76.2%) + CLIP-S zero-shot (63.3%) gives about 77.7-78.0% (the paper's text and table disagree). BiT-1k (82.85%) combined only with lower-accuracy models (best 77.44%) reaches 86.66%. — [Gontijo-Lopes et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2110.12899)
- Fort, Hu & Lakshminarayanan: independently initialised networks explore "entirely different modes" in function space. Checkpoints or subspace samples along one trajectory cluster within a single mode, and "the decorrelation power of random initializations is unmatched by popular subspace sampling methods". — [arXiv 1912.02757](https://arxiv.org/abs/1912.02757)
- Purucker & Beel (AutoML 2023, 71 AutoGluon datasets):
  - For ROC-AUC, CMA-ES weight optimisation overfit and greedy ensemble selection (GES) won. Normalising the weights (GES-like implicit constraints) fixed it.
  - Average non-zero members: about 12.9 (raw CMA-ES), 6.3 (normalised), 5.8 (GES).

  — [arXiv 2307.00286](https://arxiv.org/abs/2307.00286v1); [PDF](https://arxiv.org/pdf/2307.00286)
- TabArena (Erickson et al. 2025): "ensembles across models advance the state-of-the-art in tabular machine learning". Ensembling hyperparameter configurations strongly affects model rankings. Some deep-learning models are over-represented in cross-model ensembles because of validation-set overfitting. (The abstract page gave no gain numbers.) — [arXiv 2506.16791](https://arxiv.org/abs/2506.16791)
- NVIDIA Kaggle Grandmasters Playbook: hill climbing starts from the best single model and adds others with weights, keeping only blends that improve validation. A 1st place (Predict Calorie Expenditure) used a hill-climbing blend of XGBoost, CatBoost, NNs and linear models. — [NVIDIA blog](https://developer.nvidia.com/blog/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data) (content via search summary)
- An NVIDIA write-up of an LLM-agent workflow reports a 1st-place churn solution built as a 4-level stack of 150 models selected from 850. (From a search summary; not fetched.) — [NVIDIA blog](https://developer.nvidia.com/blog/winning-a-kaggle-competition-with-generative-ai-assisted-coding/)
- MLWave Kaggle Ensembling Guide (mirrors only; the original mlwave.com page could not be reached):
  - "calculate Pearson correlation and average models that are the least correlated"
  - uncorrelated models make errors on different inputs and so "autocorrect" each other
  - weight the best model more, since otherwise inferior models can overrule it
  - geometric mean and rank averaging are listed as variants

  — [Gist outline of the guide](https://gist.github.com/yingminc/f03fd5efbb1662150bf9705ac044a906); [reading digest](https://evah.github.io//2017-02-05/ensemble)

### Inferences
- Our legs (pairwise logit corr 0.97-0.995) sit in Gontijo-Lopes' "reinit / hyperparameter" regime, where pairwise ensemble gains are well under 1 point even on ImageNet. The big gains there needed a different training DATASET or objective. A TabR on the same features and labels is unlikely to reach that regime. Expect a TabR contribution of order 1e-4 at most, consistent with the Q1 table.
- **Under equal weights, family counts ARE the weights.** If the blend has, say, 12 GBDT legs and 1 TabR, the retrieval family weighs 1/21 whatever its optimal weight is. In my binormal model (Q1 setup, TabR 0.8395, r=0.97 to the legs, seed-to-seed r=0.99), TabR's LDA-optimal weight is about 0.26 versus 0.048 at equal weight. Gain from adding TabR seeds:

  | TabR seeds K | as K separate members | as one seed-averaged member |
  |---|---|---|
  | 1 | +12.9e | +12.9e |
  | 2 | +22.9e | +13.0e |
  | 3 | +30.6e | +13.1e |
  | 5 | +41.0e | +13.1e |

  At r=0.98, TabR's optimal weight is only about 0.08, extra seeds barely matter (+1.7e to +2.7e), and K=5 can turn slightly negative. So "duplicate the family" helps only when the family is under-weighted AND genuinely distinct. This is effectively manual weighting: decide K from a prior (e.g. balancing families), not from a V2 search, and check with Siddhant whether it counts as weight tuning under the ban.
- Purucker & Beel's ROC-AUC overfitting result, plus the hive's own CV-to-public gap (about 0.0055) and equal > Caruana on public (0.83529 vs 0.83495), point the same way. Constrained or equal weighting is the robust choice for AUC, and V2-measured blend deltas of order 1e-5 are below what V2 can resolve.
- TabArena's warning (DL models over-represented in ensembles through validation overfitting) is a caution for retrieval NNs: a TabR that looks diverse on V2 may partly be fitting V2 noise.

### Gaps
- No published diminishing-returns curve (ensemble AUC vs number of equal-weight members) for large tabular Kaggle blends was found. The MLWave guide's quantitative examples (majority vote, correlation tables) could not be retrieved from the original page.
- No primary source was found that directly compares "more seeds of strong families" against "add weaker diverse families" under equal weighting on tabular AUC tasks.

---

## Q3. Strength-preserving diversity techniques: which keep solo strength and lower correlation?

### Takeaway
The evidence favours diversity that comes from WHAT the model sees or how it was trained (different data views, objectives, architectures) over diversity forced through the loss. Joint or negative-correlation-style diversity training fails to generalise for deep nets (learner collusion), and PAC-Bayes diversity optimisation helped only small networks. Seeds give free strength but little decorrelation; trajectory snapshots give even less. Distilling from the ensemble or training on its residual pushes the model toward the ensemble or makes it weak: the hive's own residual-offset test was dead.

### Cited Findings
- **Joint training / negative-correlation-style learning:** Jeffares, Liu, Crabbé & van der Schaar (NeurIPS 2023) decompose the joint ensemble objective into member strength and diversity. Members "collude" to inflate apparent diversity (offsetting shifts that cancel in the average). This does not generalise and gives a larger generalisation gap. Interpolating from independent to joint training, joint training gives the worst test performance; a partial mix can sometimes beat independent training. — [NeurIPS 2023 proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/2bde8fef08f7ebe42b584266cbcfc909-Abstract.html); [arXiv 2301.11323](https://arxiv.org/pdf/2301.11323)
- A 2026 paper disputes the collusion explanation as the whole story, attributing the failure to deep-ensemble inductive biases or the loss landscape rather than the joint objective itself. — [arXiv 2610.26347](https://arxiv.org/pdf/2610.26347)
- **Diversity-promoting PAC-Bayes training (Ortega et al. 2022):**
  - P2B-Ensemble "effectively induces ensembles with higher diversity that have better generalization performance" for MLP50 and LeNet5.
  - For ResNet20 it "does not induce ensembles with much higher diversity" and performs similarly or worse; the authors attribute this to large models in the interpolation regime, where training-set diversity is about zero.
  - "high diversity is consistently linked to a higher performance gap" between average member loss and ensemble loss.

  — [Ortega et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2110.13786)
- **Seeds vs snapshots / subspace:** random initialisations give far more function-space decorrelation than subspace or trajectory sampling. — [Fort et al., arXiv 1912.02757](https://arxiv.org/abs/1912.02757)
- **Different training methodology / data view:** error inconsistency, and the resulting ensemble gain, rise from reinit to hyperparameters, architecture, framework and dataset (Q2 numbers). Differently-trained models learn overlapping but not nested feature sets. — [Gontijo-Lopes et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2110.12899)
- **Hive evidence on residual / offset training:** XGB boosted from an LR logit (base_margin) scored V2 0.83906 (-0.00194 solo) and +0.00002 in the blend, marked DEAD. — local git commit 8afdcb8 ("lr-offset", repo history)
- **Hive evidence on TabR retrieval-theory probes:** entity target-encoding, trend and affinity features were all at or below 0 forward. — local git commit 642c199 (repo history)

### Inferences
- Ranking for TabR, given equal weights and the "no strength trade" rule (inference from the above plus the Q1 rule):
  1. **Change what TabR retrieves on (input view / representation), not its loss.** A retrieval key space built from a different feature view than the GBDTs use is the closest analogue to Gontijo-Lopes' "different training methodology". Keep it only if solo AUC holds at 0.839 or better; then test the Q1 diagnostic (residual AUC > 0.5, w* > 1/(2(M+1))).
  2. **Multiple TabR seeds** (whole-model re-inits, not snapshots): free solo strength; decorrelation is low but nonzero. Whether to add them as one averaged member or as K members is the family-weight decision in Q2.
  3. **Avoid** negative-correlation / joint-diversity losses against the other legs (Jeffares: worse test; Ortega: no help for large nets), and avoid snapshot or SWA checkpoints as "diverse" members (Fort).
  4. **Distillation from the ensemble** should RAISE correlation with the ensemble (the student imitates the ensemble average), which shrinks d_k - D r_E. This is a theoretical expectation, not a sourced result. Use KD for solo strength only if it also raises the residual signal.
  5. **Training on the ensemble's residual / hard examples (boosting-style)** maximises the residual signal by construction but tends to make the member weak and noisy on its own. The hive's LR-offset result (-0.00194 solo, +0.00002 blend) fits that pattern. Under EQUAL weights a weak residual model is especially risky, because it gets the full 1/(M+1) weight whatever its quality.
- Time-bagging (fit on different date windows) is a plausible strength-preserving decorrelator under the CV-to-public drift, but I found no quantitative source; treat it as untested.
- A practical, row-independent diagnostic for any candidate (no weight search):
  1. On V2, compute z_ens = mean logit (or the actual prob-mean logit) of the current legs.
  2. Fit z_TabR ~ a + b z_ens on negatives.
  3. The residual's AUC on V2 > 0.5 means positive marginal value.
  4. Fit logistic regression y ~ z_ens + z_TabR; the implied weight w* = beta_TabR / (beta_ens + beta_TabR) must exceed about 1/(2(M+1)) for an equal-weight add to help.

  Use it to choose between TabR variants, not to set blend weights.

### Gaps
- No sources were retrieved this session for DivDis (Lee et al. 2022), D-BAT, snapshot-ensemble numbers (Huang et al. 2017) or ensemble-distillation correlation effects. DivDis and D-BAT target underspecification under distribution shift, and their effect on in-distribution AUC ensembles is unverified.
- No quantitative study of time-window bagging for tabular AUC ensembles was found.
- The Jeffares et al. test-metric numbers were not extracted (qualitative result only).

---

## Q4. Probability mean vs logit mean vs geometric mean; calibration effects; allowed per-model monotone calibration

### Takeaway
For cross-entropy, logit averaging (the normalised geometric mean) is the combiner under which diversity is a clean, label-independent term. Accuracy differences between logit and probability averaging are usually small on balanced data, with some evidence for logit averaging under imbalance. For AUC the key fact is scale: an equal mean is only "equal" if members share a scale. At 5% prevalence the probability mean is close to an odds mean, which gives more weight to members with wider (over-confident) logit spread; an under-dispersed member effectively vanishes. Monotone per-member calibration fit on non-test rows (Platt/temperature, or a frozen reference-quantile transform) is row-independent and equalises scale.

### Cited Findings
- Wood et al.: for Bregman losses the exact decomposition uses the "centroid" combiner. For KL / cross-entropy that is the normalised geometric mean, "equivalent to averaging the network logits". With the arithmetic mean of probabilities, the ensemble cross-entropy is still at most the average member loss, but "the ambiguity becomes dependent on the label" (a "dependency" term, Prop. 15-16). — [Wood et al. (ar5iv)](https://ar5iv.labs.arxiv.org/html/2301.03962)
- Buchanan, Pleiss & Cunningham (NeurIPS 2023 workshop): on balanced data, "no significant difference between logit and probability ensembles in terms of accuracy and ranked calibration". On long-tailed data, logit ensembling gives gains when combined with imbalance-bias-reduction losses. (No numbers on the page.) — [NeurIPS 2023 workshop page](https://neurips.cc/virtual/2023/81570)
- MC-dropout study (CIFAR-10): logit averaging keeps accuracy roughly unchanged but raises confidence. For an under-confident model it cut ECE from 12.03% to 5.44%. The authors still recommend probability averaging for safety-critical use, because higher confidence can hurt the separation of correct from incorrect predictions. — [CEUR-WS Vol-3215 paper 19](https://ceur-ws.org/Vol-3215/19.pdf)
- A heterogeneous multimodal deep-ensemble study: logit averaging was most accurate at every ensemble size, uncalibrated probability averaging worst, and calibrated probability averaging in between. — [arXiv 2607.05019](https://arxiv.org/pdf/2607.05019)
- A fast.ai forum comparison was inconclusive (each method won on different datasets); this is anecdotal. — [fast.ai forum](https://forums.fast.ai/t/ensembling-logits-or-probabilities/81723/4)
- Wu & Gales: well-calibrated members do not guarantee a well-calibrated ensemble, and even perfectly calibrated members can give an ensemble that is not top-label calibrated. Calibration should be checked and applied on the ensemble output. — [arXiv 2101.05397](https://arxiv.org/pdf/2101.05397)
- Su & Liu / Fisher-LDA (Q1): the AUC-optimal linear combination weights each score by its discriminative strength relative to its (co)variance. Scale therefore enters the effective weight directly. — [PMC5823017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5823017)

### Inferences
- **Scale = hidden weight (derived).** In a logit mean, member k's effective weight is proportional to its logit scale. If TabR's logits have half the within-class SD of the others (e.g. retrieval smoothing or label-smoothed targets), it effectively gets half its nominal 1/(M+1). In a probability mean at about 5% prevalence, p is approximately exp(logit) on most rows. The mean then behaves like an odds mean (a soft-max over members), dominated by whichever member is most confident on a row. An over-confident member dominates the top of the ranking; an under-dispersed one vanishes.
- **First check (cheap):** compare TabR's within-class logit SD and its Platt slope (fit on V2 or train-OOF rows) with the other legs'. A slope far from the legs' typical slope means TabR's nominal equal weight is not its real weight.
- **Allowed, row-independent fixes (all fit on train or validation rows, then frozen):**
  - Per-member Platt / temperature scaling (logit -> a_k logit + b_k), then a logit mean or probability mean. Under a logit mean only a_k matters for AUC; b_k is irrelevant to ranking. a_k is proportional to the member's own discrimination, so this is closer to Fisher weighting with a diagonal covariance than to an ensemble weight search. Members are nearly equal in strength here, so it mainly removes scale artefacts.
  - Frozen reference-quantile transform: map each member's score through the empirical CDF of that member's own V2 or train-OOF predictions, then probit, then average. This is the row-independent version of rank averaging (a fixed monotone map per member, not cross-row ranking of the test batch) and puts all members on a common Gaussian scale.
  - Isotonic per member is allowed but can create ties (flat steps) that cost AUC resolution; prefer smooth maps.
- The normalised geometric mean for binary equals sigmoid(mean logit), and the plain geometric mean of p is close to the logit mean at low p (log p is approximately logit when p is small). The "geometric mean" option is therefore essentially the logit mean here.
- With a CV-to-public gap, calibration maps fit on V2 may not transfer exactly, but a shared base-rate shift moves every member's intercept similarly and does not change a logit-mean ranking. Slopes, the part that matters for AUC weighting, should be more stable than intercepts.
- For the decision on TabR: if the hive keeps the probability mean, check that TabR's probability scale matches the GBDTs'. If TabR is under-confident, it is being silently down-weighted (part of why a decent TabR might add "nothing"). If it is over-confident, it may be hurting the blend's top ranks.

### Gaps
- No source specifically studies probability-mean vs logit-mean for ROC-AUC with about 5% positives and 20 near-identical members. The odds-mean / dominance argument above is my derivation.
- No published evidence was found on the frozen reference-quantile ("probit of reference CDF") transform as an ensemble normaliser for AUC; its row-independence is by construction, but its benefit is untested.
- The claim that Platt slopes transfer better than intercepts under the hive's V2-to-test shift is untested.
