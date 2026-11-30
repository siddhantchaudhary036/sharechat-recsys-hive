# Source: aryadev7 (AD7) notebook "exp54"

- **Who:** aryadev7 ("AD7"; not found on the public LB under that name, so probably on a team with another name)
- **Link:** https://www.kaggle.com/code/aryadev7/exp54
- **Date pulled:** 2026-11-24 23:40 via `kaggle kernels pull -m` (last run 2026-11-24 07:38). GPU T4.
- **Licence:** none stated (Kaggle default; public notebook, Apache 2.0 under Kaggle ToS). Read-only reference.
- **Files:** `exp54.ipynb` is one cell that zlib+base64-decodes and `exec`s 4 files. They were extracted as data (not executed) into `extracted/`: pipe.py, nnlib.py, defs33.py, exp54.py.
- **What:** out-of-time backtest of the author's "s12" submission blend. Fold A fits Oct 25-26 and scores 27-28; fold B fits 25-27 and scores 28.
  - Features: ID target encodings + counts with leave-one-day-out (user f5, f18, creator f23, post f24); 49 cosines/dots + 14 norms; KMeans content clusters (k=64/512) on item vectors with cluster encodings; creator "debut rate".
  - Models: 14 XGB + 10 CatBoost (GPU Lossguide) + 14 MLPs (two-tower u*p block, PLE, an optional pairwise AUC loss).
  - Blend: family logit means, weighted .35/.25/.25/.15.
- **Known score:** none printed (no saved outputs); the s12 submission script is not in these files.
- **Compliance read:** request_id dropped (pipe.py:10); encodings use fit-row labels only; no test statistics. Minor backtest-only leak: category maps built from all train (defs33.py:13).
