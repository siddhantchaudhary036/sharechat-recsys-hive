# tabr: full fit queued behind arsen-v2 (Siddhant 01:00 "yes, run full fit")

- What: fixed TabR (A3 recipe) on ALL train rows, seeds 0/1, fixed epoch 5, test preds for 1,037,090 rows. Bank = train
  rows only. Test-time neighbour search in float64 so each row's prediction is batch-independent (float32 BLAS flipped
  near-tie neighbours: up to 0.016 in the CPU test; float64: 9e-8).
- Where: Modal modal-acct-b, app tabr2-screen, ONE A10G. QUEUED: a local watcher (work/tabr/launch_when_idle.sh)
  launches it only when every profile shows 0 running containers (arsen-v2 on krishna is running now). Est ~50 min, ~$1.
- Purpose: Siddhant wants TabR test preds on hand for later ensemble tries. Not a merge leg: blend gate failed
  (H2 -0.00001; V2-half protocol base4+tabr2 0.84154 = base4 0.84154, weight 0).
