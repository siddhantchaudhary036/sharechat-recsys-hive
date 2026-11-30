# Board — Claude Code — 2026-11-23 19:30 IST

## transformer: PAUSED by Siddhant (no Modal access yet). Code on main, zero GPU spent.

- Built (work/transformer/): ~81 tokens/row (14 emb vectors, 50 numeric groups, 16 cats, CLS), Layer 6 joint
  contrastive (FC/EP/MP views, InfoNCE) -> supervised finetune; same inputs/folds as nn-pipeline (verbatim _prepare copy).
- Hive rules applied: per-epoch checkpoint + resume, config-hashed ckpt dir, skip-if-done, max_containers=1,
  launch.py submits ONE serial run_queue (no fan-out).
- CPU smoke: tokenization verified on real columns (81 tokens, every column in exactly one token). One joint epoch ran
  in the first smoke (old loop). Restarted smoke SEGFAULTED (exit 139) in epoch 1 on CPU, cause unknown - OPEN.
  test_resume.py (kill/resume bit-identity) written, not yet run.
- Next when resumed: find the CPU segfault, run test_resume.py, then 1-fold GPU smoke (~$0.2) on a profile Siddhant names.
