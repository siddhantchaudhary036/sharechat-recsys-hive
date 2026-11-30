"""Same-split LightGBM partner for the ensemble test.

Trains LightGBM on the identical 60k time split and 626-feature view
the retrieval runs use (fit = first 48k, val = last 12k) and dumps val
predictions to preds/preds_gbdt60k.npz. This is the blend partner: the
retrieval leg earns its place only if the blend beats this solo.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

from smoke import load_smoke_frame

DATA = "/home/hatch/workspace/sharechat-dayone/data/raw/train.parquet"


def main():
    x, y = load_smoke_frame(DATA, 60000)
    n_fit = int(0.8 * len(x))
    dtr = lgb.Dataset(x[:n_fit], label=y[:n_fit])
    params = {"objective": "binary", "learning_rate": 0.05,
              "num_leaves": 63, "min_data_in_leaf": 40,
              "feature_fraction": 0.8, "bagging_fraction": 0.8,
              "bagging_freq": 1, "seed": 0, "num_threads": 2,
              "verbose": -1}
    m = lgb.train(params, dtr, num_boost_round=400)
    p = m.predict(x[n_fit:])
    print(f"[gbdt] same-split LightGBM val AUC {roc_auc_score(y[n_fit:], p):.4f}")
    import os
    os.makedirs("preds", exist_ok=True)
    np.savez_compressed("preds/preds_gbdt60k.npz", preds=p,
                        y=y[n_fit:])


if __name__ == "__main__":
    main()
