# monotone-xgb: claim + GPU plan (Siddhant 25 Nov ~13:45, "Monotone-constrained XGB (one GPU run)")

- What: the 1771ead8 V2 recipe (exactly the N1 control) + monotone_constraints on 29 features: 25 latent sums and
  feature214/221/222/223. Directions are picked on V2 fit rows only, and must hold on both halves of the fit window
  (work/monotone/directions.py).
- Judge: V2 solo vs ctrl 0.84100 + Caruana V2-half blend, plus a free CPU 48-60h horizon proxy (work/monotone/horizon.py).
- GPU: ONE container, Modal modal-acct-b, L4, app mono-xgb. Seeds 0/1 run in sequence, ~15-25 min, ~$0.3.
  Checkpoints go to /vol/mono/V2/. Control is not re-run.
- Serialization: lr-offset and the N1 fix batch also target bruno L4. I checked `modal container list` (empty) right
  before launching; please queue behind mono-xgb until it finishes.
- 14:25: launched (fc-01M88YMJN67GCZPC6RF6FT2RBR) after bruno went idle (tabr-n1 done 14:21). lr-offset is next in line.
- Prior art: sid W4 "monotone" arm (d6ecc707) crashed on an evals bug in all 4 folds, never logged; that design was
  different anyway (top-20 univariate, strict decile check).
- 14:38: mono-xgb DONE, bruno GPU free (lr-offset: go). V2 0.84087 vs ctrl 0.84100 (-0.00013, both seeds down). Full write-up in LOG.
