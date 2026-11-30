# tabr: GPU screen running on modal-acct-b (Siddhant 23:35 "yes, run the screen")

- GPU SLOT TAKEN: Modal modal-acct-b, app `tabr2-screen`, ONE A10G container, started 23:39 IST.
  Every other profile was idle at launch. Please queue any GPU job behind it (serialization rule).
- What: fixed TabR (local sandbox champion A3 = Muse arch + self-match exclusion + bank = all fit rows with 50%
  sampled per batch + TabM PLE encoding) on the merge fold contract, folds K3 + V2, seeds 0 + 1. Fixed epoch 5.
- Why: local sandbox fixes = +0.0021 solo (2/2 folds), 2-seed bag +0.0012. Merge-2 TabR (0.83592) got 0 Caruana weight.
- Gate: run Caruana H2 with the new tabr leg; continue to 4 folds x 6 seeds only if held-out gain >= +0.0002.
- Est. ~1.5 h, ~$2 of bruno's ~$17.7 November credit. Checkpoint per epoch; CPU resume test bit-identical.
- Writes only /vol/tabr2/ on bruno's sid-sharechat volume. Code: work/tabr/tabr_modal.py, test_tabr_modal_cpu.py.
