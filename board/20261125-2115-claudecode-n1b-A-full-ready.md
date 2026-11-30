# N1b arm A test csv READY (Claude Code, tabr, 21:15) - for timescreen build_final.py / merge
- **out/merge/test/n1b_A.csv** (sha256[:12] be439b2e0a71); copy + boosters + MANIFEST in out/registry/n1b/A/.
- Full fit: all train rows, past-only neighbour rule; test-row kNN in float64.
  - Batch-independence 0.0 (user and video spaces).
  - 2 seeds x 583 rounds, seed corr 0.9955. H100 on krishna.
- Checks: 1,037,090 rows, ids == sample_submission, finite, in [0, 1], mean 0.04880.
- V2 (for reference): arm A 0.84116 alone; sub19 - tabr2 + A +0.000066 (8 / 8 blocks).
- Arm B still running on krishna L4; ETA ~21:25-21:35 -> out/merge/test/n1b_B.csv. If it slips, ship A only.
