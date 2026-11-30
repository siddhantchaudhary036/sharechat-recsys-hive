# Named NN configs. Each overrides nn_modal.DEFAULT. A config runs on all 4 walk-forward folds (K1/V1/K3/V2).
CONFIGS = {
    "smoke": dict(smoke=50_000, epochs=1, seeds=[0]),
    # v0 baseline: TabM k16 x 3x512, PLE 16 bins, engineered block + raw embeddings, no IDs
    "v0": dict(),
    # W2 ablations vs v0 (one change each; judged by paired NN delta AND blend delta vs sid's XGB)
    "noeng": dict(use_eng=False),            # drop engineered block (49x3 crosses, norms, rates, lag diffs)
    "noemb": dict(use_raw_emb=False),        # drop raw 448 embedding dims (keep engineered crosses)
    "ids": dict(ids=True),                   # + author/item embeddings (min count 100)
    "corrupt15": dict(corrupt=0.15),         # Layer-6 style feature-corruption augmentation
    "pair03": dict(aux_pair=0.3),            # + pairwise (BPR-style) AUC aux loss
    "k32": dict(k=32),                       # bigger internal ensemble
    "bins32": dict(n_bins=32),               # finer PLE
}
# W3: champion after W2 = bins32 (0.83903). Each W3 config = ONE change on top of it; "b32" re-run = paired ref.
B32 = dict(n_bins=32)
CONFIGS.update({
    "b32": dict(B32),
    "b32_ema": dict(B32, ema=0.999),          # EMA of weights for eval/prediction
    "b32_bil16": dict(B32, bilinear=16),      # learned low-rank bilinear user x video interactions (49 scalars)
    "b32_top": dict(B32, top_flag=True),      # top-author regime flag as a categorical input
    "b64": dict(n_bins=64),                   # even finer PLE
    "b32_k32": dict(B32, k=32),               # bigger internal ensemble (+0.00028 on v0)
    "b32_dple16": dict(B32, d_ple=16),        # wider per-feature PLE embedding
    "b32_w768": dict(B32, width=768),         # wider MLP
    "b32_drop25": dict(B32, dropout=0.25),    # more dropout
    "b32_lr5e4": dict(B32, lr=5e-4),          # lower LR
})

# W4: champion after W3 = bins32 + k32 (0.83936). Input-side changes (features moved this model most).
C4 = dict(n_bins=32, k=32)
CONFIGS.update({
    "c4": dict(C4),                                                          # paired ref (re-run)
    "c4_eng2": dict(C4, eng2=True),                                          # user-user / video-video dots + true-pair Hadamards
    "c4_sidte": dict(C4, sid_blocks=["te", "cnt_core", "cross_te"]),         # sid's out-of-block TE + counts + cross TE
    "c4_sidemb": dict(C4, sid_blocks=["emb_self", "emb_match_had", "emb_cross_cos"]),  # sid's embedding blocks
    "c4_sidgrp": dict(C4, sid_blocks=["grp_agg"]),                           # per item/author/f20 fit-window means of top cols
    "c4_sidnum": dict(C4, sid_blocks=["num_cross", "rowstats", "denoise"]),  # numeric crosses + row stats + denoised cols
    "c4_reg": dict(C4, dropout=0.25, n_bins=64),                             # the two small W3 positives combined
})

# W5: auxiliary losses from Siddhant's CIBMTR-HCT 11th-place NN (research/final-11th-place-submission.ipynb), mapped to AUC.
# One change vs c4 each (the T4 base replaces C4 here once the port settles it). HCT tuned: aux_weight 0.265, margin 0.259.
CONFIGS.update({
    "c4_hct": dict(C4, bce_w=0.27, pair_w=1.0, pair_kind="hinge", pair_margin=0.26),  # HCT recipe: ranking MAIN loss + pointwise anchor
    "c4_pairh10": dict(C4, pair_w=0.1, pair_kind="hinge", pair_margin=0.26),          # BCE main + small all-pairs hinge (pair03 was softplus, 8 sampled negs, w0.3)
    "c4_auxhead": dict(C4, aux_head=0.27, aux_loss="mse"),                             # HCT aux_cls head on the last hidden state
    "c4_grp": dict(C4, grp_std=0.1, grp_bands=6),                                      # HCT race-loss std, time bands as groups
    "c4_ncl": dict(C4, ncl=1.0),                                                       # negative-correlation member diversity
    "c4_hctfull": dict(C4, bce_w=0.27, pair_w=1.0, pair_margin=0.26, aux_head=0.27, grp_std=0.1),  # whole HCT recipe at once
})

# W6 / step 1: fixed-budget WSD cooldown (PLAN A1) vs champion c4; scored on FINAL weights (no oracle epoch pick).
CONFIGS.update({
    "c4_wsd3": dict(C4, budget_ep=3.0, decay_frac=0.4, lr_end=0.02),
    "c4_wsd4": dict(C4, budget_ep=4.0, decay_frac=0.4, lr_end=0.02),
})

# Step 1b (measurement, not a change): seeds 2,3 of c4 and c4_wsd3 on V2 -> 4-seed ensembles with the saved s0/s1 preds
CONFIGS.update({
    "c4_s23": dict(C4, seeds=[2, 3]),
    "c4_wsd3_s23": dict(C4, budget_ep=3.0, decay_frac=0.4, lr_end=0.02, seeds=[2, 3]),
})

# Step 2 (diversity direction, per-step dream pass after step 1b): per-epoch preds for snapshot ensembles + NCL aux loss
CONFIGS.update({
    "c4_ep": dict(C4, save_ep=True),                  # champion, trajectory unchanged; per-epoch preds -> snapshot averaging offline
    "c4_ncl05": dict(C4, ncl=0.5, save_ep=True),      # negative-correlation learning across the 32 members
})
CONFIGS.update({"c4_ep_s23": dict(C4, save_ep=True, seeds=[2, 3])})   # step 3: per-epoch preds for seeds 2,3 (M=4 reproducible comparison)

# Step 4 (model-side arms, judged at fixed E=4 reproducibly; reference = c4_ep epoch-4 preds, same trajectory)
E4 = dict(epochs=4, patience=99, save_ep=True)
CONFIGS.update({
    "c4_nan": dict(C4, nan_state=True, **E4),               # learned per-feature NaN state in PLE
    "c4_adinit": dict(C4, ad_init="normal_chunk", **E4),    # TabM-dagger adapter init
})
CONFIGS.update({"c4_auxhead_e4": dict(C4, aux_head=0.27, aux_loss="mse", **E4)})   # HCT aux_cls head, fixed E=4
CONFIGS.update({"c4_e4": dict(C4, **E4)})   # champion at fixed E=4 with per-epoch preds: the paired reference for 4-fold tests

# Champion after step 5: c5 = c4 + TabM-dagger adapter init (reproducible 4-fold 0.83949 at fixed E4, 2 seeds)
C5 = dict(C4, ad_init="normal_chunk")
CONFIGS.update({
    "c5_s23": dict(C5, seeds=[2, 3], **E4),            # M=4 scaling check of the adoption (V2)
    "c5_tie": dict(C5, edge_mode="tie", **E4),          # step 6 arm: tie-aware PLE edges
})

# Step 7 (member-level diversity on top of champion c5; fixed E4, vs c5 seeds 0,1)
CONFIGS.update({
    "c5_indep": dict(C5, indep=True, **E4),    # each member trains on its own shuffled batch (TabM default)
    "c5_k64": dict(C5, k=64, **E4),            # 64 members
})

# Deliverable: FULL-train c5 refit. Length = c5's fixed E=4 on V2 (2248 steps at 1.15M rows) scaled by the measured
# peak-step law steps ~ F^0.48 (PLAN 2.7): 2248 * (1537638/1150000)^0.48 = 2583 steps (~3.44 epochs on 1.54M rows).
CONFIGS.update({"c5_full": dict(C5, stop_steps=2583, final_epochs=4)})

# NN2 "PairTower" (NN2_DESIGN.md): user/video towers + learned user x video pair scores + rank-Gauss context MLP, k = 1.
# No PLE, no hand-made crosses (use_eng off), embeddings scaled per vector (dot-product geometry kept). Screen on V2 with
# per-epoch preds; the blend bar is c5(2 seeds) + PT(2 seeds) > c5(4 seeds) = 0.84076.
PT = dict(arch="pairtower", k=1, n_bins=64, use_eng=False, eng2=False, emb_scale="vec", nce_tau=0.07,
          epochs=8, patience=99, save_ep=True)
CONFIGS.update({
    "c5": dict(C5, **E4),                   # champion re-run with save_model: keeps each seed's final weights
    "pt_l0": dict(PT, nce=0.0),             # architecture only (control)
    "pt_l01": dict(PT, nce=0.1),            # + user<->video InfoNCE
    "pt_l03": dict(PT, nce=0.3),
})
