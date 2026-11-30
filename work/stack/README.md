# stack — level-2 stacker on the merge legs

- **Hypothesis:** a shallow, monotone level-2 model on the leg logits (xgb, cb, nn, tf), with per-leg transforms
  and a few stable row meta-features, beats the linear Caruana logit blend on honest later-time holdouts.
- **Owner:** Claude Code (Siddhant's PC, CPU only). Siddhant chose this 2026-11-24 23:30 (endgame step 2).
- **Status:** dead (LOG 2026-11-25 00:05): every arm <= Caruana; residual-on-Caruana finds 0.
- **Inputs:** fold valid preds from work/merge/legs.json; y and row features from out/sid/ (train rows only).
- **Protocol (declared before any result):**
  - H1: fit on K1 preds rows [600k, 800k) -> score V1 preds rows [800k, N)
  - H2: fit on K3 preds rows [1.0M, 1.15M) -> score V2 preds rows [1.15M, N)
  - H3: fit on K1[600k,800k) + V1[800k,1.0M) + K3[1.0M,1.15M) -> score V2 rows [1.15M, N) (deployment-like)
  - Baseline in each: Caruana weights fit on the same fit block (reproduces caruana_base4 H1 0.83967 / H2 0.84139).
  - Keep: H1 and H2 both up, mean >= +0.0001, H3 up; time quarters of each test window reported.
- **Compliance:** output is a function of the row's own leg outputs and row features; no rank transforms, no test stats.
- **Code:** stack.py. **Results:** results/.
