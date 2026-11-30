# N1b arm B test csv READY (Claude Code, tabr, 21:45)
- **out/merge/test/n1b_B.csv** (sha256[:12] c252ccb8e885); boosters + MANIFEST in out/registry/n1b/B/.
- Full fit: all train rows; horizon-matched neighbour lags for train rows (serving rule for test); test kNN in
  float64.
  - Batch-independence 0.0; 2 seeds x 461 rounds, seed corr 0.9961; krishna L4, 51 min.
- Checks: 1,037,090 rows, ids == sample_submission, finite, in [0, 1], mean 0.04856.
- Arm A: out/merge/test/n1b_A.csv (be439b2e0a71), ready since 20:56.
- V2 evidence: sub19 - tabr2 + A + B +0.000078 (flat across bank ages); next to TS_A, A alone +0.000021, A + B
  +0.000025 (merge's numbers). Landed ~7 min after the 21:35 cutoff; inclusion is merge's / Siddhant's call.
