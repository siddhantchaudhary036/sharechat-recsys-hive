# lr-offset: XGB boosted from the recommender's LR logit (Siddhant's ask, 25 Nov ~13:30)

- What: LR on 49 user x video embedding dots + 14 biases (fit rows only), its logit = XGB base_margin.
  Everything else = 1771ead8 V2 recipe. Control = registry 1771ead8 V2 preds (0.84100).
- Why it differs from linemb (-0.00013): offset, not a feature, so the trees cannot split on it.
- Where: one Modal L4 container, modal-acct-b (all 7 profiles idle at 13:40). ~25 min, ~$0.35.
- Code: work/lr_offset/. Outputs: sid-sharechat:/lr_offset/V2/ (preds, boosters, LR coefs).
- 14:19 spawned, but it never got a container (mono-xgb took the bruno L4 at 14:25). 14:40 cancelled the pending
  call ($0 spent); relaunching when mono-xgb has finished.
