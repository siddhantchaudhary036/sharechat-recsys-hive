# Assumption register

One line per interpretation of the data or the leaderboard. Status is
ASSUMED until a test with a number is written next to it. An ASSUMED line
never goes into LESSONS.md and never closes a feature family (AGENTS.md).
Dreaming passes list the ASSUMED lines that the most hours depend on.

Format: `- [STATUS] claim. Test: what was run. Result: number. Source: LOG # / file.`

## ShareChat entries, re-graded in the 2026-11-30 postmortem

- [WRONG] The 14 embedding heads come from a frozen, pretrained two-tower
  model and do not drift. Test: none was run during the competition
  (LOG #147, #151; LESSONS nn-pipeline step 8). Result: 2nd place showed
  the model learns online; a post's vector moves along its viewers' user
  vectors after watches. The usable signal is in LATER rows (a leak);
  past-only movement added ~+0.0001 for them. The test that would have caught it: distinct
  post vectors per item ID (feature18), then (v_next - v_this) . u_this
  against watched.
- [WRONG] The 0.87+ public group is explained by request/slate signal.
  Test: none; only request size's univariate AUC (0.757) was measured.
  Result: row model + request size is ~0.888 (2nd-place write-up); about
  0.03 of the top was something else.
- [TESTED by 2nd place] A row-only model tops out near 0.84. Their row-only
  track: hold-out 0.8411, public 0.83441; ours public 0.83529. Our own
  "row-only ceiling ~0.84" belief was right.
- [TESTED, misread] Item watch rates and watcher prototypes add 0 on top
  of c5. Test: residual probes, LOG 2026-11-24 14:20. The number was
  right; "the embedding block is saturated" did not follow from it. The
  information lived in other rows.
- [TESTED] The int columns are counters, ages and timestamps, not IDs.
  Test: full-file census, research/feature-semantics-audit.md. Not tested:
  how one post's counters change between its own rows.
