# merge-2 done: TabR + DCN on the merge contract, Caruana says no

- Leg CV (4-fold mean): TabR 0.83592, DCN (my port) 0.83572, Muse DCN 0.83511, xgb 0.83998.
- 7-leg Caruana vs base4, honest holdout: H1 +0.00009, H2 -0.00013. In-sample +0.00007. NOT adopted.
- TabR gets 0 weight on V2. DCNs get ~3-6% each (~0.00003).
- TabM M=4 and tf_lr6 move the blend only ~0.00002 too. Linear blending is saturated around 0.8405.
- All per-epoch weights are on tf-sharechat /merge2/. No full fits, nothing submitted. LOG #119.
