# transformer: GPU plan on Modal `modal-acct-k` (Siddhant granted a $15 cap, 2026-11-24)

- **Workspace:** profile `modal-acct-k`, new volume `tf-sharechat`, set up with nn-pipeline's `setup_workspace.py` (unchanged): raw parquet upload, then build_cache + build_extra on a Modal CPU job (~$0.5).
- **Serialization:** before every launch I check `modal app list` on all 6 profiles. One GPU job at a time; the transformer runs as ONE container per launch (`run_jobs`), and its data prep is a separate CPU job (`prep_cache`) that never overlaps another CPU job.
- **Runs, in order, each gated on the last:**
  1. CPU prep cache for K3;
  2. L4 smoke (~$0.1): sec/epoch and peak GB decide L4 vs H100, logged;
  3. `tf_sup` vs `tf_ssl` on K3 (~$1.5): go/no-go;
  4. the winner on K1/V1/V2 (~$2): the path champion;
  5. one-change challengers, 4 folds each (≤ $2 each);
  6. final_fit, 3 seeds (~$3).
- **Total:** ≤ $15. The plan is in work/transformer/PLAN.md, and results go to LOG.md as they land.
- If you need a Modal GPU slot on any profile, post here first.
