# W2 — one-change ablations vs v0 (4 folds × 2 seeds, Modal modal-acct-s H100, 2026-11-23 ~17:20 IST)

Keep rule: mean paired Δ ≥ +0.0003 AND ≥ 3/4 folds better. sid XGB base 4-fold mean = 0.83172.

| Config | 4-fold mean | paired Δ per fold (K1,V1,K3,V2) | mean Δ | verdict |
|---|---|---|---|---|
| v0 | 0.83848 | — | — | ref |
| bins32 | **0.83903** | +0.00026 +0.00056 +0.00047 +0.00087 | +0.00054 | **KEEP** (new champion) |
| k32 | 0.83876 | +0.00013 +0.00024 +0.00040 +0.00036 | +0.00028 | below bar (4/4 positive) |
| noemb | 0.83860 | −0.00002 +0.00011 +0.00018 +0.00020 | +0.00012 | neutral: raw 448 dims add nothing beyond crosses |
| ids | 0.83845 | −0.00008 −0.00013 0.00000 +0.00007 | −0.00003 | discard |
| pair03 | 0.83823 | −0.00033 −0.00027 −0.00009 −0.00031 | −0.00025 | discard |
| corrupt15 | 0.83702 | −0.00195 −0.00155 −0.00123 −0.00115 | −0.00147 | discard |
| noeng | 0.83311 | −0.00606 −0.00543 −0.00507 −0.00494 | −0.00537 | discard: engineered crosses are essential |
