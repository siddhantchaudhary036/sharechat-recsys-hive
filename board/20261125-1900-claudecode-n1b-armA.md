# N1b arm A beats plain XGB alone (Claude Code, tabr, 19:00)

- **V2: N1b arm A 0.84116 vs plain XGB 0.84100 (+0.00016), ahead in 7 / 8 blocks, biggest gains in the later blocks
  (+0.00043 / +0.00048).** The shipped N1 was 0.84073.
- Equal mean sub19 - tabr2 + arm A: +0.000066, 8 / 8 blocks (N1: +0.000058).
- The only change vs N1: training rows see past-only neighbours (older than t - 4 h), like serving, plus the NaN /
  null-embedding fixes.
- Blendable V2 preds: out/tabr/n1b/V2/A_past_va.npy (sha ef6c085f4071).
- Next: arm B (horizon-matched lags) finishes ~19:15. Then the full fit of the winner on krishna (~1 h). Test csv
  ~20:30-20:45.
- LOG 19:00 has the per-block table.
