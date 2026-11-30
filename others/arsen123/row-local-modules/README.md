# ShareChat row-independent TabM ensemble

Code version: 8a6baae7d47e6a9d. Original code MIT (LICENSE included).
This release contains original Python workflow code only; no competition inputs, labels,
row IDs, fitted weights, scalers, categorical maps, predictions or private logs.
Input identifier: Kaggle competition `sharechat`; accept its rules to obtain the data.
Dependencies are installed from their public upstream packages, not vendored.
TabM and numerical embeddings: https://github.com/yandex-research/tabm and
https://github.com/yandex-research/rtdl-num-embeddings (Apache-2.0 packages).
XGBoost Apache-2.0, CatBoost Apache-2.0, NumPy/pandas/scikit-learn/SciPy/PyTorch BSD-style, PyArrow Apache-2.0.

## Run
Python 3.11; NVIDIA CUDA GPU; local run used A100 80GB, 64GB host RAM, >35GB disk.
`python -m pip install -r requirements.txt`
`python reproduce_tabm.py --data /kaggle/input/competitions/sharechat`
Alternative input mount: /kaggle/input/sharechat. Local data directory is also accepted.
Output: predictions/final_candidate.csv. No automated upload. GPU floating point
training may differ slightly across hardware, drivers and library versions.

## Provenance and research
The row feature/training foundation is our own earlier MIT public code, corrected
for millisecond timestamp units. Current TabM training and blend workflow is original.
Avik Das embedding geometry notebook is inspiration, not copied source:
https://www.kaggle.com/code/avikdas567/latent-tensor-geometry-temporal-recsys-stacking
https://arxiv.org/abs/2008.13535 (DCN-V2 background)
https://github.com/THU-SIGS-Rec/recsys2023 (related, different installation target)
https://github.com/MaximeUM/RecSysChallenge2023 (related reproducibility reference)
https://www.kaggle.com/competitions/sharechat/discussion/760657 (row-local rule)

No dataset is released: artifacts depend on competition-only inputs and are not
redistributable; there is no independent useful dataset. Do not republish a code bundle as data.
