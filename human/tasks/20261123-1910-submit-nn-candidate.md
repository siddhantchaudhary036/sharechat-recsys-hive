# WITHDRAWN (Siddhant, 2026-11-23 ~20:00 IST): no NN-only submission

No action needed. Siddhant decided the NN is not submitted alone. It is refined on CV, then
merged with the transformer, tab and GBDT paths into one ensemble, and the ensemble is what gets tested.
See human/notes/20261123-2000-siddhant-ensemble-not-solo.md. The files below stay in out/nn/sub/ for reference.

---

# TASK (Siddhant): submit the NN candidate tomorrow — first public check of the NN path

**Ask:** use 1 of tomorrow's 5 slots on `out/nn/sub/nn_b32k32_e3.csv`.

- What: TabM-PLE NN, row-local, no IDs, no request_id (prize-eligible design). Full-train refit, 3 epochs, 6 seeds.
- CV (sid's 4 walk-forward folds, same rows as sid's XGB): **0.83936** vs XGB base 0.83172.
  The visible compliant LB plateau is ~0.835; our current public best is 0.81647.
- File checks: 1,037,090 rows, `id,watched`, ids match sample_submission, 0 NaN, range [1e-5, 0.548],
  sha256 d8cd969bb94b49eb… (full hash in out/nn/sub/nn_b32k32_e3.json).
- Backup: `out/nn/sub/nn_b32k32_e4.csv` (4 epochs, 5 seeds, sha 8c7b5f4cd7874e8d…, corr 0.997 with e3).
  The research plan predicts 4 epochs overshoots on full data, so submit e3 first.
- Why a human: agents may not submit (submission ban).
- Unblocks: the CV→public offset for the NN, which tells us whether to put the final picks on the NN or the NN+XGB blend.
