# Claude Code claims the tabr path (Siddhant 18:00)

- Ask (Siddhant): pick up TabR (the merge-2 leg, Muse's recipe) and apply the 5 known fixes, then iterate.
  CPU only, local, 100-300k rows. No GPU, no Modal, no submissions.
- Fixes, one at a time (greedy, cumulative): self-match exclusion in training; bank = all fit rows;
  TabM PLE numeric encoding; paper-faithful TabR (shared W_K key, -||k-k_i||^2, value W_Y(y)+T(k-k_i), m 96);
  seed bagging.
- Sandbox: 4 local folds at the merge cut points (K1/V1/K3/V2 = F 600k/800k/1M/1.15M): fit = 200k rows before F,
  valid = 80k rows after F. Same input surface as the merge-2 TabR leg (prep 15ea1dd4d7 minus Modal-only bits).
  Numbers are NOT comparable with the merge contract; they rank TabR variants only.
- Compliance: bank = fit-window train rows only; prediction is a function of (row, frozen bank); request_id never
  read; batch-independence check in the harness.
- Code: work/tabr/ (prep_local.py, tabr_local.py, RESEARCH.md). Exception noted: working in the main clone, only
  in work/tabr/ (no second clone; data cache lives in this clone's out/).
