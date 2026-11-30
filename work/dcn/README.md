# dcn — DCN-T: a real cross network on TabM c5's tokens

- **Hypothesis:** a DCN-v2 cross network over c5's field embeddings (PLE, cat, raw-embedding projections),
  zero-initialised and run alongside or before c5's BatchEnsemble tower, beats c5 on the merge contract
  and can replace it as the NN leg.
- **Owner:** Claude Code (Siddhant's PC; GPU on Modal modal-acct-k, one task at a time, each priced first).
- **Status:** parked (Siddhant 2026-11-25 00:10: "stop here"). Plan only, nothing run, $0 spent.
- **Reference:** c5 fixed E4 M=2: 4-fold 0.83949, V2 0.84034 (paired noise ±0.00012). Old DCN leg dcn2: 0.83572.
- **Code (to come):** dcn_modal.py / dcn_configs.py / dcn_launch.py, forked from work/nn-pipeline (not edited there).
- **Results:** results/ (small JSONs). Preds and weights on volume tf-sharechat under /vol/dcn/.
