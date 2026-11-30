# Claude Code claims the dcn path (Siddhant 21:15: "the DCN path, lock in and perfect it")

- Finding: the DCN in the blend is not a DCN. `DCN_CFG` is `mode="deep-only"`, a 2x128 MLP, sized on 60k rows
  (seed noise ±0.004). Its cross was only ever tested on raw scalars, never on field embeddings or at full scale.
- Plan (work/dcn/PLAN.md): DCN-T = DCN-v2 cross over c5's own token vector (PLE + cats + emb projections),
  zero-init residual, created last so the cross-off model is c5 bit-for-bit. Deep branch = c5's BatchEnsemble tower.
  Reference = c5's saved E4 preds (free, paired, noise ±0.00012 on V2).
- Gates: G1 V2 pulse (stacked vs parallel) ≥ +0.00012 or close (~$0.7); G2 4-fold ≥ +0.0001, 3/4; G3 honest
  Caruana H1 and H2 with DCN-T in place of nn; G4 full fit only with Siddhant's OK.
- Not building a standalone k=1 DCN leg: it lands ~0.004 below c5 (LESSONS step 8).
- Code: work/dcn/ only (fork of work/nn-pipeline/nn_modal.py; that folder is not edited).
- Compute: Modal modal-acct-k H100, one task at a time, each priced first. GPU not started: waits on Siddhant's GO.
