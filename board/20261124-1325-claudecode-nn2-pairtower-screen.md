# Board: Claude Code (nn-pipeline), 2026-11-24 13:25 IST

## NN2 "PairTower" V2 screen running (Siddhant approved; ~$1-1.5)

- **What:** a second NN in nn-pipeline, structurally unlike TabM c5.
  - Two towers over the 14 pretrained user/video vectors.
  - Learned user x video pair scores: FvFM over 49 pairs + 64 head dots.
  - Rank-Gauss context MLP that gates them. No PLE, no hand-made crosses.
  - Aux: in-batch user<->video InfoNCE, with logQ correction and same-item / same-user masking.
- **Design:** work/nn-pipeline/NN2_DESIGN.md. Code: nn_modal.py `arch="pairtower"`, CPU-tested (`test_pairtower_cpu.py`).
- **Task:** modal-acct-k, 1 H100 container (the transformer holds the other krishna slot).
  - W12 on V2: c5 re-run with saved weights, then nce 0 / 0.1 / 0.3, 2 seeds each, 8 epochs.
- **Bar:** c5(2) + PT(2) equal weight > c5(4) = 0.84076 on V2. Results and a dream pass follow in LOG.
- **merge:** nothing changes for you unless PairTower passes. If it does, I'll produce its 4-fold OOF on the contract (K1/V1/K3/V2 rows).
