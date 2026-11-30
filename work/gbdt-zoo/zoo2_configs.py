"""GBDT zoo-2 (ensemble spam) configurations — ShareChat RecSys.

Replicates the reference CIBMTR 11th-place pattern (see
~/workspace/user/files/final-11th-place-submission.ipynb): VOLUME x DIVERSITY.
That notebook crossed model class x target/loss x feature view x params into
~27 full K-fold OOF producers and blended them. Here the axes are:

  model class : LightGBM / XGBoost / CatBoost (native cats) / linear (SGD)
  feature view: named cv_harness group lists (below) + numeric masks
  loss/target : binary logloss, lambdarank (LGB), rank:pairwise (XGB),
                positive-class weighting (sample weights / scale_pos_weight /
                CatBoost auto_class_weights)
  params/seed : 2-3 param sets per class; seed variants of the anchors

DIFFERENCE FROM THE NOTEBOOK (compliance): its blend used rankdata() —
RANK TRANSFORMS ARE BANNED in this competition. All zoo-2 outputs are raw
probabilities; blending downstream is probability averaging / Caruana greedy
selection on the OOF pool only.

Feature views (harness group names — see work/cv/cv_harness.py):
  F1     base_numeric + ids_categorical + emb_geometry        (= harness A)
  F1R    F1 + emb_raw (448 dims)                              (= harness B)
  F1RNV  base + ids + geo_nv (video norms only) + emb_raw     (FE config)
  FTE    F1R + te_past (past-only author/item TE, smooth=100)
  FTEREG FTE + author_regime (EDA-2 author-regime features)
  FBLK   F1R + block_stats (313-512 z-scored row stats)
  FPRUNE F1R with feature588-622 dropped from base_numeric (dead region)
  F512   numerics restricted to feature464-538 + ids + emb_raw (strong zone)
  FNUMR  base_numeric + emb_raw (numeric only, for the linear leg)
  FNUMTE FNUMR + te_past (numeric only, for the linear leg)
"""

VIEWS = {
    "F1":     {"groups": ["base_numeric", "ids_categorical", "emb_geometry"]},
    "F1R":    {"groups": ["base_numeric", "ids_categorical", "emb_geometry",
                          "emb_raw"]},
    "F1RNV":  {"groups": ["base_numeric", "ids_categorical", "geo_nv",
                          "emb_raw"]},
    "FTE":    {"groups": ["base_numeric", "ids_categorical", "emb_geometry",
                          "emb_raw", "te_past"]},
    "FTEREG": {"groups": ["base_numeric", "ids_categorical", "emb_geometry",
                          "emb_raw", "te_past", "author_regime"]},
    "FBLK":   {"groups": ["base_numeric", "ids_categorical", "emb_geometry",
                          "emb_raw", "block_stats"]},
    "FPRUNE": {"groups": ["base_numeric", "ids_categorical", "emb_geometry",
                          "emb_raw"],
               "drop_num": [f"feature{i}" for i in range(588, 623)]},
    "F512":   {"groups": ["base_numeric", "ids_categorical", "emb_raw"],
               "keep_num_range": (464, 538)},
    "FNUMR":  {"groups": ["base_numeric", "emb_raw"]},
    "FNUMTE": {"groups": ["base_numeric", "emb_raw", "te_past"]},
}

_LGB_A = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=1.0)
_LGB_B = dict(learning_rate=0.03, num_leaves=127, min_data_in_leaf=100,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=1.0)
_LGB_C = dict(learning_rate=0.03, num_leaves=255, min_data_in_leaf=100,
              feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=1.0)
_XGB_A = dict(learning_rate=0.05, max_depth=6, subsample=0.8,
              colsample_bytree=0.8, reg_lambda=1.0, min_child_weight=10)
_XGB_B = dict(learning_rate=0.03, max_depth=8, subsample=0.8,
              colsample_bytree=0.6, reg_lambda=1.0, min_child_weight=10)
_CAT_A = dict(learning_rate=0.05, depth=6, l2_leaf_reg=3.0)
_CAT_B = dict(learning_rate=0.03, depth=8, l2_leaf_reg=3.0)

LEGS = {
    # ---------------- LightGBM (16) ----------------
    "lgb_f1_a":     {"lib": "lgb", "view": "F1", "params": _LGB_A, "seed": 42, "max_rounds": 4000},
    "lgb_f1r_a":    {"lib": "lgb", "view": "F1R", "params": _LGB_A, "seed": 42, "max_rounds": 4000},
    "lgb_f1r_b":    {"lib": "lgb", "view": "F1R", "params": _LGB_B, "seed": 42, "max_rounds": 4000},
    "lgb_f1r_c":    {"lib": "lgb", "view": "F1R", "params": _LGB_C, "seed": 42, "max_rounds": 4000},
    "lgb_f1r_et":   {"lib": "lgb", "view": "F1R", "params": dict(_LGB_B, extra_trees=True), "seed": 42, "max_rounds": 4000},
    "lgb_f1rnv_a":  {"lib": "lgb", "view": "F1RNV", "params": _LGB_A, "seed": 42, "max_rounds": 4000},
    "lgb_fprune_a": {"lib": "lgb", "view": "FPRUNE", "params": _LGB_A, "seed": 42, "max_rounds": 4000},
    "lgb_f512_a":   {"lib": "lgb", "view": "F512", "params": _LGB_A, "seed": 42, "max_rounds": 4000},
    "lgb_fte_a":    {"lib": "lgb", "view": "FTE", "params": _LGB_A, "seed": 42, "max_rounds": 4000},
    "lgb_fte_b":    {"lib": "lgb", "view": "FTE", "params": _LGB_B, "seed": 42, "max_rounds": 4000},
    "lgb_ftereg_a": {"lib": "lgb", "view": "FTEREG", "params": _LGB_A, "seed": 42, "max_rounds": 4000},
    "lgb_fblk_a":   {"lib": "lgb", "view": "FBLK", "params": _LGB_A, "seed": 42, "max_rounds": 4000},
    "lgb_f1r_rank": {"lib": "lgb", "view": "F1R", "params": _LGB_A, "seed": 42, "max_rounds": 4000, "objective": "lambdarank"},
    "lgb_f1r_pw2":  {"lib": "lgb", "view": "F1R", "params": _LGB_A, "seed": 42, "max_rounds": 4000, "pos_weight": 2.0},
    "lgb_f1r_a_s7": {"lib": "lgb", "view": "F1R", "params": _LGB_A, "seed": 7, "max_rounds": 4000},
    "lgb_fte_a_s7": {"lib": "lgb", "view": "FTE", "params": _LGB_A, "seed": 7, "max_rounds": 4000},
    # ---------------- XGBoost (8) ----------------
    "xgb_f1_a":     {"lib": "xgb", "view": "F1", "params": _XGB_A, "seed": 42, "max_rounds": 3000},
    "xgb_f1r_a":    {"lib": "xgb", "view": "F1R", "params": _XGB_A, "seed": 42, "max_rounds": 3000},
    "xgb_f1r_b":    {"lib": "xgb", "view": "F1R", "params": _XGB_B, "seed": 42, "max_rounds": 3000},
    "xgb_f1r_spw2": {"lib": "xgb", "view": "F1R", "params": _XGB_A, "seed": 42, "max_rounds": 3000, "scale_pos_weight": 2.0},
    "xgb_f1r_spw4": {"lib": "xgb", "view": "F1R", "params": _XGB_A, "seed": 42, "max_rounds": 3000, "scale_pos_weight": 4.0},
    "xgb_f1r_pair": {"lib": "xgb", "view": "F1R", "params": _XGB_A, "seed": 42, "max_rounds": 3000, "objective": "rank:pairwise"},
    "xgb_fte_a":    {"lib": "xgb", "view": "FTE", "params": _XGB_A, "seed": 42, "max_rounds": 3000},
    "xgb_fte_b":    {"lib": "xgb", "view": "FTE", "params": _XGB_B, "seed": 42, "max_rounds": 3000},
    # ---------------- CatBoost (8) ----------------
    "cat_f1_a":     {"lib": "cat", "view": "F1", "params": _CAT_A, "seed": 42, "max_rounds": 1500},
    "cat_f1r_a":    {"lib": "cat", "view": "F1R", "params": _CAT_A, "seed": 42, "max_rounds": 1500},
    "cat_f1r_b":    {"lib": "cat", "view": "F1R", "params": _CAT_B, "seed": 42, "max_rounds": 1500},
    "cat_fte_a":    {"lib": "cat", "view": "FTE", "params": _CAT_A, "seed": 42, "max_rounds": 1500},
    "cat_fte_b":    {"lib": "cat", "view": "FTE", "params": _CAT_B, "seed": 42, "max_rounds": 1500},
    "cat_f1r_acw":  {"lib": "cat", "view": "F1R", "params": _CAT_A, "seed": 42, "max_rounds": 1500, "auto_class_weights": "Balanced"},
    "cat_ftereg_a": {"lib": "cat", "view": "FTEREG", "params": _CAT_A, "seed": 42, "max_rounds": 1500},
    "cat_f1r_a_s7": {"lib": "cat", "view": "F1R", "params": _CAT_A, "seed": 7, "max_rounds": 1500},
    # ---------------- Linear (2) ----------------
    "lin_fnumr":    {"lib": "lin", "view": "FNUMR", "params": dict(alpha=1e-5), "seed": 42, "max_rounds": 25},
    "lin_fnumte":   {"lib": "lin", "view": "FNUMTE", "params": dict(alpha=1e-5), "seed": 42, "max_rounds": 25},
}

# Launch batches (disjoint tag lists, one detached Modal run each)
BATCHES = {
    "SMOKE": ["lgb_f1_a", "xgb_f1_a", "cat_f1_a"],
    "LGB1": ["lgb_f1r_a", "lgb_f1r_b", "lgb_f1r_c", "lgb_f1r_et",
             "lgb_f1rnv_a", "lgb_fprune_a", "lgb_f512_a"],
    "LGB2": ["lgb_fte_a", "lgb_fte_b", "lgb_ftereg_a", "lgb_fblk_a",
             "lgb_f1r_rank", "lgb_f1r_pw2", "lgb_f1r_a_s7", "lgb_fte_a_s7"],
    "XGB": ["xgb_f1r_a", "xgb_f1r_b", "xgb_f1r_spw2", "xgb_f1r_spw4",
            "xgb_f1r_pair", "xgb_fte_a", "xgb_fte_b"],
    "CAT": ["cat_f1r_a", "cat_f1r_b", "cat_fte_a", "cat_fte_b",
            "cat_f1r_acw", "cat_ftereg_a", "cat_f1r_a_s7"],
    "LIN": ["lin_fnumr", "lin_fnumte"],
}
