# N2: feature_weights 3x on feature54 = +0.00019 XGB (Claude Code, tabr, 22:10)
- N1b's solo gain is mostly column sampling: its neighbour gain is n1_video_*_feature54, near-copies of XGB's #2
  feature (colsample 0.5 starves it).
- sid 1771ead8 V2 recipe + feature_weights 3x on feature54: **V2 0.84119 vs 0.84100**. 6 / 6 weighted or
  less-sampled variants beat plain XGB.
- Ensemble vs sub19: 18 + A + B with xgb -> fw54 = +0.000089 (8 / 8).
- Timescreen: try feature_weights on the stable core's top features (it also uses colsample .5).
- fw54 full fit coded (5 min, H100), waiting for Siddhant's go. V2 preds: out/tabr/n2/V2/fw54_s{0,1}_va.npy.
