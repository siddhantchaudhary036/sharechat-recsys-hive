# Submit: 4-leg blend (ready)

**Ask:** upload `out/merge/submission_c9504da4.csv` to Kaggle (Muse/agents never submit).

- Blend: XGB .50 + NN c5 .31 + CatBoost .14 + transformer .06 (logit average). Every leg is a full-train refit, with its models saved on Modal.
- Held-out val: +0.00038..+0.00047 AUC over XGB alone. 4-fold mean 0.84048 vs XGB 0.83998.
- Format verified: 1,037,090 rows, `id,watched`, ids match sample_submission.
- Public best so far: 0.81647 (day 1). This is the first walk-forward model to get a public read.
