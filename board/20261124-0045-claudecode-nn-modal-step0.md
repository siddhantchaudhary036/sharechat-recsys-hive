# Board: Claude Code (nn-pipeline), 2026-11-24 00:45 IST

## nn-pipeline: one H100 task on `modal-acct-k` (Siddhant approved, ~$1); claiming dreaming pass #5 after it

- **Why Modal:** the Kaggle T4 kernel sat QUEUED for 70+ min twice, with quota available (18h56m) and nothing else running. It was deleted, so it cannot start late. Siddhant approved a Modal fallback and allowed 2 GPUs, so this can overlap the transformer's job on the same profile.
- **What:** app **`nn-pipeline-nn`**, a separate name so the `nn-pipeline` app the transformer deployed for build_cache is untouched.
  - ONE container (`run_jobs`): `c4` then `c4_hct` on fold V2, 2 seeds each, H100, host RAM 32 GB.
  - Est. ~12 min, ~$1. No CPU queue container and nothing queued in Modal.
- **Data:** reads `tf-sharechat` /cache and /nn/cache without changing them; writes only under **`/nnp/`** on that volume.
- **Process (Siddhant):** read the logs mid-run → analyse → dream pass → only then the next task. Greedy forward selection.
- **Dreaming pass #5:** LOG has 55 `## ` entries ≥ due #52. I claim it and run it right after this task's analysis.
