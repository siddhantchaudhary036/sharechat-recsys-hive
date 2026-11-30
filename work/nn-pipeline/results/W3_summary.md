# W3 — one-change ablations on bins32 (4 folds × 2 seeds, Modal modal-acct-s H100, 2026-11-23 ~17:35-17:50 IST)

Ref b32 re-run = 0.83903, identical to W2: runs reproduce. sid XGB base = 0.83172.

| Config | 4-fold mean | paired Δ (K1,V1,K3,V2) | mean Δ | verdict |
|---|---|---|---|---|
| b32 (ref) | 0.83903 | — | — | ref |
| b32_k32 | **0.83936** | +0.00027 +0.00018 +0.00050 +0.00041 | +0.00034 | **KEEP** (new champion) |
| b32_drop25 | 0.83913 | +0.00011 +0.00007 +0.00021 +0.00004 | +0.00011 | below bar (4/4 +) |
| b64 | 0.83913 | +0.00018 +0.00005 +0.00017 +0.00002 | +0.00010 | below bar (4/4 +) |
| b32_top | 0.83906 | 0.0 −0.0001 +0.00021 +0.00002 | +0.00003 | neutral |
| b32_dple16 | 0.83905 | −0.0001 −0.00002 +0.0002 0.0 | +0.00002 | neutral |
| b32_lr5e4 | 0.83891 | | −0.00012 | discard |
| b32_w768 | 0.83890 | | −0.00012 | discard |
| b32_ema (0.999) | 0.83879 | | −0.00024 | discard |
| b32_bil16 | 0.83854 | −0.00042 −0.00047 −0.00049 −0.00055 | −0.00048 | discard |

Blend with sid XGB at w_NN=0.8: champion b32_k32 = 0.83961 (+0.0079 over XGB alone).
Reading: model-side knobs are saturating (≤0.0003 each); the big lever so far was inputs (crosses +0.0054). W4 = input-side.
