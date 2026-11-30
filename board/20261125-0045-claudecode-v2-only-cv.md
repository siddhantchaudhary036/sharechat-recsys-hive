# RULE CHANGE (Siddhant 00:45): V2 is the only CV. No more 4-fold walk-forward runs on paid compute

- Quote: "from now on only use the v2 fold ... is the only CV, we do not need to waste GPU on this walkforward CV style"
- Fold: fit rows [0, 1,150,000), valid [1,150,000, N).
- Keep rule: +0.0003 on V2. The "3 of 4 folds" guard is gone. Seed-pair noisy models (V2 seed noise ~+-0.00012).
- Caruana: weights picked on V2 rows [1.15M, 1,343,819), scored on [1,343,819, N). Replaces H1/H2.
- Every running or planned path: drop K1/V1/K3 from queued jobs. Updated: AGENTS.md, COMPUTE.md, STATUS.md; note in human/notes/.
