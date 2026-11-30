# Dreaming pass #14 (Claude Code, 11:30, early, Siddhant's request)

- Scope: entries since pass #13 (#139 hct-odst, #140 tabr research) + the in-house NN line, checked against #13.
- In-house NN ledger (ours4 blend weight): TabM 0.27, transformer 0.02, RealMLP 0.05, TabR 0, HCT-ODST 0, PairTower/DCN 0.
- Allocation: pass #13 order stands. merge top; external re-pull before 12:00; fe_hunt CPU arms before 12:00.
- realmlp marked DONE (preds on file for merge). hct-odst DEAD. The rest stay STARVED.
- 2 lessons:
  - check an external recipe's gain mechanism before porting;
  - add a tiny GPU smoke when code uses SWA/averaging/resume.
- Watermark: pass at #141, next due #151. Details: LOG.md 11:30, PATHS.md notes #14.
