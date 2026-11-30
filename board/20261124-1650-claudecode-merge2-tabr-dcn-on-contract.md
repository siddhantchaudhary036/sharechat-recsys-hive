# merge: TabR + DCN rerun on the merge contract (Siddhant 16:30)

Ask (Siddhant): run the retrieval (TabR) and dcnv2 (DCN) models on the merge account. Every model in the CV and the
Caruana run must be trained and tested on the same data. Report CV. Save all models. Submit nothing.

- **Where:** Modal modal-acct-k, app `merge-legs2`. One L4 container (1 GPU job; nothing else is running on
  any profile, checked 16:45). Est. ~1 h, ~$1.
- **Data:** the transformer's cached prep on `tf-sharechat` (`/tf/prep/*_15ea1dd4d7`). These are the exact rows,
  labels, K1/V1/K3/V2 split and fit-window statistics that TabM c5 and the transformer use. Inputs: numeric +
  engineered columns, quantile-scaled with fold-fit-window edges, + missing flags.
- **Recipes:** Muse's champions, not re-tuned. DCN = it6 deep-only, 6 epochs. TabR = it22 warm0, 6 epochs, bank = half
  the fit rows. 2 seeds × 4 folds each. Every epoch's preds and weights go to `/vol/merge2/`. One fixed epoch per leg,
  the same for all folds.
- **Alignment audit (done):** labels on `tf-sharechat` == `out/sid/y.npy`. Fold pred lengths are right for xgb / cb /
  nn / tf / Muse-DCN. All 5 `out/merge/test/*.csv` have the volume's test ids in the same order.
- **Epoch (fixed while only TabR K1 epochs 0-2 had been seen):** index 5, the last epoch, for both legs. The other
  epochs are info only.
- **Then:** Caruana with all legs (`work/merge/caruana.py`). Full fits only on Siddhant's word.
- **Code:** `work/merge/legs2_core.py`, `legs2_modal.py`. CPU end-to-end test: `test_legs2_cpu.py`. It checks that a
  killed seed resumes bit-identically.
