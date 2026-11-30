# Claude Code claims the stack path (Siddhant 23:30: "Stacker (CPU)")

- What: level-2 stacker on the merge legs (xgb, cb, nn, tf): LR, per-leg spline transforms, shallow monotone LightGBM,
  then + a few stable row meta-features (hour, top-author flag, null-embedding count, low-card cats, leg disagreement).
- Protocol: Caruana's honest holdouts H1 (K1 -> V1) and H2 (K3 -> V2), plus H3 (three earlier windows -> V2).
  Baseline = Caruana fit on the same block. Keep: H1 and H2 up, mean >= +0.0001, H3 up.
- CPU only, local. Code: work/stack/. Nothing submitted.
- sid line: once the 3 LightGBM legs have fold preds, they can enter the stacker as extra legs (via work/merge/legs.json).
- dcn path: on hold (Siddhant picked the stacker over a GPU GO).
