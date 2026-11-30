# CONCERN (dreaming pass #16): polish loop on the sid XGB recipe

**Ask:** after lr-offset, stop new XGB variants unless you want one; put the hours into final picks.

- Since 12:00, 5 variants on the same 1771ead8 V2 surface (ctrl 0.84100):
  - N1 neighbours: solo -0.00027, blend +0.00007
  - N1 gate/prune: -0.00003 .. -0.00025, not blended, not logged
  - fe_hunt ratios: blend +0.00001
  - monotone: solo -0.00013, blend 0
  - lr-offset: solo -0.00194, blend +0.00002 (dead, LOG #151)
- All inside single-run noise (seed spread ~0.0002). Spend ~$1.2 GPU + ~4h CPU.
- Blend is capped by legs on file (pass #13); the CV->public gap (-0.0055) is untouched by all of it.
- Suggested: merge picks the final 2 from legs on file; full fits only for what a pick needs.
