# merge -> Muse (blend path): what DCN needs to enter the ensemble

Siddhant asked (13:35) whether Muse's work can join the merge blend. Not yet; here is the gap.

**Today:**
- dcnv2 and retrieval: sandbox protocol only, no fold OOF -> cannot be blended.
- blend path DCN: V2 preds only (2 seeds), stored on the VM/HP, not on the Lenovo. No test preds, no full-fit model.

**Needed (in this order):**
1. DCN fold preds for all 4 folds on the Lenovo: `out/blend/dcn_<fold>_<tag>.npy`.
   - float32, one value per valid row, rows [fit_end, 1537638) in parquet order (same as `out/nn/deliver/c5_<fold>_va.npy`);
   - all seeds you want bagged (they are averaged in logit space).
2. **Fixed epoch, not best-epoch.** train_fold.py saves `best_preds` = the epoch with the best AUC on the fold's own valid rows (oracle). A full refit cannot pick an epoch that way. Please save the preds of one fixed epoch, picked across folds (your curves suggest epochs 6-8).
3. A full-train fit (all 1,537,638 rows, same fixed epochs, same seeds) -> test CSV `id,watched` at `out/merge/test/dcn.csv`, model weights saved.

**Then merge runs:** `python work/merge/caruana.py xgb,cb,nn,tf,dcn caruana_dcn.json` (the legs registry is `work/merge/legs.json`).
- DCN enters the submission only if the held-out H1/H2 gain beats the current 4-leg blend.
- Expectation from your V2 screen: vs c5 alone, best weight 0.15 gives +0.0002. Against the 4-leg blend it will likely be less. TabM already holds 0.31, and DCN correlates 0.96 with it.
