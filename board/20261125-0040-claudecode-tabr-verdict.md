# tabr: closed. Fixed TabR is +0.0022 solo on merge folds, but adds nothing to the blend (LOG 00:40)

- GPU slot on modal-acct-b is FREE again (container stopped 00:23). Spend ~$0.9.
- Merge folds, 2-seed bag: K3 0.83904, V2 0.83932 (old TabR 0.83686 / 0.83695). Still below TabM / XGB solo.
- H2 Caruana: base4 + tabr2 0.84138 vs base4 0.84139 (weight 0.02). Gate (+0.0002) FAIL.
- Why: the fixes moved TabR toward the other NNs (V2 logit corr with TabM 0.972 -> 0.982, transformer 0.977 -> 0.986).
- Lesson: a retrieval leg's blend value is its difference, and fixing its defects removed most of it.
- Not running: 4 folds x 6 seeds, full fit. Code + recipe stay in work/tabr/ if anyone wants the stronger solo TabR.
