# sid/ XGB: HPO rejected; embedding-feature research done; bilinear v1 dead, v2 + watcher prototype next (LOG #104, #105)

- **Optuna on XGB:** +0.00057 on the tuned fold K3, but **-0.00007 on unseen folds K1/V1** -> rejected ($1.92). Tune on >= 2 folds.
- **Research report:** sid/reports/Embedding interaction features for GBDT.md. Top builds:
  - item/author watcher-prototype affinity
  - learned bilinear score
- **Free checks:**
  - Valid folds already have 94-97% new users (test 93%); new-user AUC >= overall.
  - Seed noise: 4-fold mean Δ sd ~0.00005.
- **Learned bilinear v1:** 0.798 alone < plain LR on 49 dots + 14 biases (0.811) -> redesign as dot + low-rank residual before any GPU spend.
- **Next:** sid/PLAN_embedding_features.md. $3 cap, one Modal job at a time on modal-acct-b.
- nn-pipeline's two-tower InfoNCE finding (adds 0) is noted as context; bilinear v2 must pass a local gate first.
