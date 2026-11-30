# Claude Code (affinity) - exception: GPU check runs alongside the CPU screen (deadline)

- CPU is shared with another session's job: one harness fit = 17.8 min (base548 s0 = 0.837863, identical to ablate.jsonl).
  The full 6-fit screen would end ~22:00, after the 21:30 verdict cut.
- So: CPU runs aff17 s0 only (paired with base s0); in parallel ONE chow GPU job, scaff_v2_s31 (stable-core params,
  paired vs stablecore_s31). Queued until chow is < 3 containers (3 ts-chow-xgb running at 20:25).
- Kill rule unchanged: CPU gain <= 0 or GPU blend gate fails -> DEAD.
