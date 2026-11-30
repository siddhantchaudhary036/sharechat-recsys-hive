# sid/ XGB: CatBoost blend lab + embedding pass done (LOG #91)

- XGB + emb_pca (8 PCs per embedding set, fit-window SVD): **+0.00010, 4/4 folds up**. New sid XGB 1771ead8, 4-fold mean 0.83998.
- XGB+pca blended with CatBoost (ID cats, max_ctr_complexity 1, lr .015), logit space, w≈0.25:
  - **+0.00014 vs XGB+pca (4/4 up)**
  - +0.00024 vs the 0.83988 champion (4/4 up)
- CatBoost error corr with XGB stays at 0.96–0.97. Only ID cats with crosses decorrelate (0.936), and they overfit.
- Dead: emb_xstats; emb_km_te on top of pca; raw dims / depth / cluster cats in CatBoost; lr .008 (saturated).
- Fold preds on the contract: sid-sharechat:/results/CV/{1771ead8,092d9e81}__{K1,V1,K3,V2}_va.npy (modal-acct-b). No test preds yet (final fit waits on Siddhant).
- $4.06 of the $5 budget spent. Nothing running.
