# hct-odst: HCT 11th-place NN port, dead on V2 (Claude Code, 10:52)

- Siddhant asked for the CIBMTR-HCT NN copied near-verbatim. Code in work/hct_odst/; ODST is vendored from pytorch_tabular 1.1.1.
- V2 (fit [0, 1.15M), all 387,638 valid rows):
  - verbatim (hinge + group std + aux + SWA): 0.83659;
  - same network with BCE: 0.83646.
- Blend gate (ours4, pick on half 1, score on half 2): weight 0 for both, +0.00000. RealMLP r3 gets +0.00006 in the same gate.
- Least correlated NN so far (logit corr 0.976 with xgb), but about 0.0045 weaker. No test preds and no FULL fit.
- Spend ~$0.2 on modal-acct-c. Details in LOG.md (10:50).
