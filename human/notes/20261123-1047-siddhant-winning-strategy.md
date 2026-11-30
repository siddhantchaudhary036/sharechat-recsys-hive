# Siddhant's winning strategy — 2026-11-23 (voice, ~10:47 IST)

From the human, near-verbatim. This is the plan. Follow it.

I am almost 100% sure the way to win this competition is:

1. **Ensemble multiple GBDT models + neural networks.** Several GBDTs
   (different algorithms/seeds/configs) and NNs, ideally with custom /
   auxiliary loss functions, combined at the end.
2. **A lot of feature engineering.** Look at the data and the problem,
   engineer different features, then intelligently iterate: put features
   in, see how the score changes, take features out. Ablation-driven,
   measured, not vibes.
3. **FIRST, before scaling anything: a really good validation pipeline.**
   K-fold cross-validation. A trustworthy CV is what lets us test and
   improve systems quickly — every feature/model decision gets judged by
   CV, not by leaderboard submissions (5/day is too scarce to steer by).

Order of operations: CV pipeline → feature engineering with ablation
against CV → GBDT ensemble + NN (custom/aux losses) → blend.

Compliance still binds everything: row-local features only, no
request_id in any form, train-only statistics, no rank transforms,
probability averaging for blends. See research/compliance-checklist.md.

## Addendum — same call, ~10:52 IST

4. **Embedding handling is a research question, not a default.** Look
   into how embedding models in problems like this are properly solved
   (learned entity embeddings in NNs, interaction modeling between the
   user/video embedding sets, etc.) and apply what fits. (Connects to
   research/v3-feature-plan.md: raw dims >> geometry summaries.)
5. **Optuna hyperparameter optimization as the final step.** Once CV,
   features, and the model zoo are in place, run Optuna studies against
   the K-fold CV score to squeeze the last points out of the top
   configs. HPO judges by CV, never by leaderboard submissions.

## Addendum 2 — same call, ~10:56 IST (GBDT zoo + diversity ensembling + reporting)

6. **GBDT zoo on the same data.** Train LightGBM, CatBoost, and XGBoost,
   each with multiple hyperparameter settings, crossed with differently
   engineered feature sets. GBDTs train fast — run the full matrix and
   record every individual result (CV + tail-OOT), not just the best.
7. **Careful ensembling, diversity-aware.** Multiple ensembling
   techniques are in scope (probability averaging, greedy selection,
   stacking on OOF). Weight members by score AND by the unique value
   each model/feature-set brings — prediction-correlation / entropy
   (diversity) analysis decides what earns a place in the blend.
8. **Feature + entropy analysis, and a running EDA line.** Keep an EDA
   agent active: what the data is, which feature blocks carry signal,
   how features/models overlap. Feature engineering claims need this
   analysis behind them.
9. **Reporting: narrate the work.** The human wants ongoing reports in
   chat: what process is running, what features were engineered, what
   models are training, and the result of each as it lands — not only
   final scores.
