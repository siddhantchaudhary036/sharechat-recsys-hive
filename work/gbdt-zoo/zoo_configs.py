"""GBDT zoo run configurations — ShareChat RecSys.

Feature sets (built from cv_harness feature groups, same names/semantics):
  F1 = base_numeric + ids_categorical + emb_geometry            (v1-equivalent)
  F2 = F1 + emb_raw                                             (+448 raw dims)
  F3 = F2 + te_ids + freq_ids                                   (v2-style TE/freq)

Each run: 5 time-block folds + tail-OOT fit + full-train fit for test preds.
Params are library-native; max_rounds is the early-stopping cap.
"""

FEATURE_SETS = {
    "F1": ["base_numeric", "ids_categorical", "emb_geometry"],
    "F2": ["base_numeric", "ids_categorical", "emb_geometry", "emb_raw"],
    "F3": ["base_numeric", "ids_categorical", "emb_geometry", "emb_raw",
           "te_ids", "freq_ids"],
    # F4 = v2's exact feature set (TE+freq, NO raw dims) — control run to
    # separate the raw-dims effect from the TE-implementation effect.
    "F4": ["base_numeric", "ids_categorical", "emb_geometry",
           "te_ids", "freq_ids"],
}

RUNS = {
    # ---- LightGBM ----
    "lgb_f1_a": {"lib": "lgb", "fset": "F1", "max_rounds": 4000,
                 "params": dict(learning_rate=0.05, num_leaves=63,
                                min_data_in_leaf=100, feature_fraction=0.8,
                                bagging_fraction=0.8, bagging_freq=1,
                                lambda_l2=1.0, seed=42)},
    "lgb_f2_a": {"lib": "lgb", "fset": "F2", "max_rounds": 4000,
                 "params": dict(learning_rate=0.05, num_leaves=63,
                                min_data_in_leaf=100, feature_fraction=0.8,
                                bagging_fraction=0.8, bagging_freq=1,
                                lambda_l2=1.0, seed=42)},
    "lgb_f2_b": {"lib": "lgb", "fset": "F2", "max_rounds": 4000,
                 "params": dict(learning_rate=0.03, num_leaves=127,
                                min_data_in_leaf=100, feature_fraction=0.8,
                                bagging_fraction=0.8, bagging_freq=1,
                                lambda_l2=1.0, seed=42)},
    "lgb_f3_a": {"lib": "lgb", "fset": "F3", "max_rounds": 4000,
                 "params": dict(learning_rate=0.03, num_leaves=127,
                                min_data_in_leaf=100, feature_fraction=0.8,
                                bagging_fraction=0.8, bagging_freq=1,
                                lambda_l2=1.0, seed=42)},
    "lgb_f3_b": {"lib": "lgb", "fset": "F3", "max_rounds": 4000,
                 "params": dict(learning_rate=0.03, num_leaves=255,
                                min_data_in_leaf=100, feature_fraction=0.7,
                                bagging_fraction=0.8, bagging_freq=1,
                                lambda_l2=1.0, seed=42)},
    "lgb_f3_c": {"lib": "lgb", "fset": "F3", "max_rounds": 4000,
                 "params": dict(learning_rate=0.05, num_leaves=63,
                                min_data_in_leaf=100, feature_fraction=0.8,
                                bagging_fraction=0.8, bagging_freq=1,
                                lambda_l2=1.0, seed=42)},
    "lgb_f4_a": {"lib": "lgb", "fset": "F4", "max_rounds": 5000,
                 "params": dict(learning_rate=0.05, num_leaves=127,
                                min_data_in_leaf=80, feature_fraction=0.75,
                                bagging_fraction=0.8, bagging_freq=1,
                                lambda_l2=1.0, seed=42)},
    # ---- XGBoost (hist) ----
    "xgb_f2_a": {"lib": "xgb", "fset": "F2", "max_rounds": 3000,
                 "params": dict(learning_rate=0.05, max_depth=6,
                                subsample=0.8, colsample_bytree=0.8,
                                reg_lambda=1.0, seed=42)},
    "xgb_f3_a": {"lib": "xgb", "fset": "F3", "max_rounds": 3000,
                 "params": dict(learning_rate=0.05, max_depth=6,
                                subsample=0.8, colsample_bytree=0.8,
                                reg_lambda=1.0, seed=42)},
    "xgb_f3_b": {"lib": "xgb", "fset": "F3", "max_rounds": 3000,
                 "params": dict(learning_rate=0.03, max_depth=8,
                                subsample=0.8, colsample_bytree=0.6,
                                reg_lambda=1.0, seed=42)},
    # ---- CatBoost (native categorical handling on id codes) ----
    "cat_f2_a": {"lib": "cat", "fset": "F2", "max_rounds": 2500,
                 "params": dict(learning_rate=0.05, depth=6, seed=42)},
    "cat_f3_a": {"lib": "cat", "fset": "F3", "max_rounds": 2500,
                 "params": dict(learning_rate=0.05, depth=6, seed=42)},
    "cat_f3_b": {"lib": "cat", "fset": "F3", "max_rounds": 2500,
                 "params": dict(learning_rate=0.03, depth=8, seed=42)},
}

# Kernel groupings (each kernel runs its tags sequentially, most important first)
KERNELS = {
    "ZK1": ["lgb_f1_a", "lgb_f2_a", "lgb_f2_b"],
    "ZK2": ["lgb_f3_a", "lgb_f3_c", "lgb_f3_b"],
    "ZK3": ["xgb_f3_a", "xgb_f2_a", "xgb_f3_b"],
    "ZK4": ["cat_f3_a", "cat_f2_a"],
    "ZK5": ["cat_f3_b"],
}
