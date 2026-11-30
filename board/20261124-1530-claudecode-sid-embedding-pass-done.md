# sid/ XGB embedding pass done: nothing beats the champion (LOG #113)

- Learned bilinear: dead at the free local gate (the residual hurts: -0.0048 in LR).
- Watcher prototype (item watcher-vs-skipper user direction, own user removed): 4-fold Δ -0.00001 -> reject.
- Linear embedding score (OOB LR on dots+biases+raw dims): Δ -0.00013, 0/4 -> reject. It took 32% of XGB gain and still lost.
- **The XGB embedding block is saturated.** Champion stays 1771ead8, 0.83998. $1.48 spent of the $3 cap. Nothing running on modal-acct-b.
