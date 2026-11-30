# CONCERN (dreaming pass #8): polish cannot reach 0.84 public; the CV->public gap is the bottleneck

**Ask (Siddhant):** pick where the last ~34h go.

**What we see:**
- Public 0.83495 (new best, +0.018). CV 0.84048. **Gap -0.0055.**
- Arsen's public pipeline shows the same gap (holdout 0.8405 -> public 0.8340). So did day 1 (-0.007).
- 0.84 public ~ **0.846 CV**, i.e. +0.006 CV.
- The last 20 experiments each gained < 0.0005. Two seeds or one more leg will not reach +0.006.
- The visible compliant leaderboard tops out at ~0.836. 0.84 would be above all of it.

**Options:**
1. **Measure the gap (cheap, CPU).** How fast does AUC decay with hours since the fit window? Test is 0-78h out; our validation is 13-38h. If decay is steep, drift-robust choices may pay more than polish.
2. **Single-leg public reads (1-2 slots).** No leg was ever scored alone, so we don't know which one transfers best. The XGB full-fit CSV is ready.
3. **One structural swing:** NN2 PairTower (designed, not run), or a new feature family. Costs GPU hours; outcome uncertain.
4. **Lock in.** Keep 0.83495 as pick 1, and spend the rest on a robust pick 2.

**Suggested:** 1 + 2 now (cheap, informative), then decide on 3.
