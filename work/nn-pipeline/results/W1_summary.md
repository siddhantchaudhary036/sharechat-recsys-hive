# W1 — v0 baseline (2026-11-23 ~16:05-16:12 IST, Modal modal-acct-a H100)

| Fold | NN v0 (2-seed avg) | seeds | best ep | sid XGB base | Δ NN−XGB | blend 0.8 NN/0.2 XGB |
|---|---|---|---|---|---|---|
| K1 | 0.83766 | 0.83683 / 0.83704 | 4/4 | 0.83008 | +0.00758 | 0.83807 |
| V1 | 0.83783 | 0.83711 / 0.83699 | 4/4 | 0.83058 | +0.00725 | 0.83834 |
| K3 | 0.83925 | 0.83875 / 0.83848 | 3/3 | 0.83299 | +0.00626 | 0.83980 |
| V2 | LOST (workspace disabled mid-run; seed-0 best 0.83816, seed-1 0.83892 @ep3 before death) | | | 0.83322 | | |

- 3-fold mean: NN 0.83825, XGB 0.83121, best fixed blend (w_NN=0.8) 0.83874 (+0.0005 over NN alone).
- NN−XGB gain is flat across every sixth of each valid window (+0.005…+0.010): no temporal decay.
- NN/XGB correlation 0.935-0.940. Top-author AUC ~0.873 vs rest ~0.808.
- Preds rescued to out/nn/W1/ (v0__K3_va sha256 f2cf9317ec06a0b8…); XGB ref preds to out/nn/xgb_ref/.
