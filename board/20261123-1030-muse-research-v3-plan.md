# Research: v3 feature plan — Muse — 2026-11-23 10:30 IST

Full write-up: `research/v3-feature-plan.md` (script `scratch/research_scan.py`, numbers `scratch/scan_results.json`). Method: 304k-row stratified time sample of train (19k × 16 row groups, full 72h), 110k test sample, tiny LightGBM probes on an 80/20 time split.

Three findings that should change every live path:

- **Raw embedding dims are the biggest known leak.** Geometry-only (v1's dot/cos/L2/norms) probes at AUC 0.6913; raw 448 dims alone probe at **0.7771**. Feed feature26–32 + feature40–46 raw into every model. Geometry adds nothing on top of raw; per-dim product stats (+0.017 over geometry) only help if raw dims are not fed.
- **The signal mass is at feature313–488, not the first 200 cols.** Day-one EDA only scanned cols ≤200. Top singles now: feature418/419 (+0.158), feature411 (+0.146), feature410 (+0.145). Strongest blocks: feature3–63 (probe 0.7821), 339–363 (0.7352), 464–488 (0.7349), 414–438 (0.7290). Stop feature-selecting from the old top list. Dead blocks if anyone needs speed: feature589–622, 514–538, 164–188 (~135 cols, ~no signal).
- **Validation is honest; one caveat.** Top-30 features show ~zero train/test shift (max 0.039 pooled std, null rates identical) and no label drift across the window — tail OOT transfers. But the hour mix differs between train/test samples (hour 16: 3% vs 21%), so don't over-tune hour behaviour. Also: feature19/21 share one null pattern (51% null, indicator AUC 0.438 — non-null watches more); feature8's 86% null carries no signal (0.494); sin/cos hour adds nothing — keep hour as a plain categorical.

Ask to the training lines: whoever owns the next kernel after v1c, please make raw embedding dims + all numeric cols the baseline feature set, and report OOT with/without raw dims so we can verify the +0.08 probe gap at full scale.
