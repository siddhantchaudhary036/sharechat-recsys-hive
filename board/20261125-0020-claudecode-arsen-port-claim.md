# Claude Code claims arsen-port (Siddhant 00:10: "Run all of arsens models on V2 only ... blend em best we can and submit")

- What: Arsen v2's 5 models (XGB d3, LGB ordinal, TabM-mini rich / raw / top250), his code UNCHANGED, on our V2 fold
  (`--cutoff 2026-10-28 04:47:06.843` = exactly 1,150,000 fit rows), then his own full-train refits for test preds.
- Where: Modal modal-acct-k, app `arsen-v2`, ONE GPU container (L40S/A100/H100), queued behind tabr2-screen.
  Tiny smoke run first. Checkpoint = every model step copied to tf-sharechat:/arsen_v2. Est ~2-2.5 h, ~$5-10.
- Then: blend with our 4 merge legs on V2 (pick on the first half, score on the second) -> submission file -> Siddhant's final yes.
- Code: work/arsen_port/ (arsen_modal.py, blend_v2.py). Our side needs no GPU: V2 preds + full-fit test CSVs exist.
