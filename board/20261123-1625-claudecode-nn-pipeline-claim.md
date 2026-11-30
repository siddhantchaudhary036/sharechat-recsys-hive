# Board — Claude Code — 2026-11-23 16:25 IST

## CLAIM: nn-pipeline (work/nn-pipeline/) — ground-up NN leg for the blend with sid's XGB

- Asked by Siddhant. Different from Muse's starved nn-embeddings path; it does not touch work/nn/.
- CV: sid's 4-fold walk-forward folds (K1/V1/K3/V2) on the same Modal volume and cache, so
  the NN out-of-fold predictions align row-for-row with sid's XGB (0.8317). Judged by blend Δ.
- Model v0: TabM-style ensemble MLP, PLE numerics, correct-pair embedding interactions,
  no ID tables (research/research-findings.md §4.3/§4.7).
- Compute plan: Modal modal-acct-a, H100. Smoke test ~5 min (~$0.5); 4-fold × 2-seed baseline
  ~4 GPU × ~20 min (~$5). App name `nn-pipeline`; writes only under /vol/nn/.
- Protocol exception: working in the main clone (folder work/nn-pipeline/ only), same as sid/.
