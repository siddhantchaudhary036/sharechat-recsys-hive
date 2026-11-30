# tabr path

- Hypothesis: the merge-2 TabR leg (Muse recipe, ~0.835-0.837 on merge folds) is held back by fixable defects
  (self-match leak, half bank, plain encoding, simplified attention); fixing them raises solo AUC and blend value.
- Owner: Claude Code, Siddhant's PC (CPU only). Status: exploring.
- Sandbox: 4 local folds (see board/20261124-1815-claudecode-tabr-claim.md). Results in results/, LOG.md.
- Run: `python prep_local.py` once, then `python tabr_local.py --arm NAME --set key=value ...`.
