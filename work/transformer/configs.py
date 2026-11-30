# Named transformer configs. Each overrides tf_train.DEFAULT (Layer 6 recipe: 6 blocks, d 128, ff 128, 8 heads,
# joint a=0.6 contrastive phase then supervised finetune). A config runs on the folds given to launch.py.
# eda_tokens.py Q3 (fit-window / early-vs-late, train only): drifting columns with no univariate signal.
# feature3 (hour, 24 values) is excluded: its "drift" is hour composition of the early vs late windows.
DRIFT_DEAD = ["feature609", "feature619", "feature621", "feature622", "feature610", "feature522", "feature620",
              "feature523", "feature612", "feature611", "feature617", "feature618", "feature613", "feature585",
              "feature614", "feature599", "feature601", "feature605", "feature595", "feature586", "feature600",
              "feature602", "feature616", "feature606", "feature596", "feature615", "feature607", "feature608",
              "feature598", "feature604", "feature603", "feature597", "feature588", "feature518"]
CONFIGS = {
    "smoke": dict(smoke=50_000, epochs_joint=2, epochs_ft=1, seeds=[0], max_minutes=10),
    "smoke_compile": dict(smoke=50_000, epochs_joint=2, epochs_ft=1, seeds=[0], max_minutes=10, compile=True),
    "smoke_sup": dict(smoke=50_000, ssl=False, epochs_sup=2, seeds=[0], max_minutes=10),   # sup-path sec/epoch
    # T1: the two arms of Layer 6's central ablation, on the same tokens / folds / seed
    # Floors (early kill, absolute): K3 TabM b32 is 0.8362 after ONE epoch and 0.8397 at best; sid XGB 0.8330.
    #   sup: best < 0.825 after 3 epochs = > 0.011 behind TabM's first epoch -> cannot reach the blend bar.
    #   ssl: the joint phase is a regulariser and may lag; only a "broken" floor (< 0.80 after 6 epochs).
    "tf_ssl": dict(floor=[[6, 0.80]]),      # joint supervised + contrastive, then finetune (paper's "joint")
    "tf_sup": dict(ssl=False, floor=[[3, 0.825]]),   # supervised only (paper's "supervised" row): paired control
    # FT-Transformer recipe as ONE challenger to tf_sup (same model size/tokens/LR): wd 1e-5 with no decay on
    # tokenizer/embeddings/norms/biases, attention dropout 0.2 / FFN 0.1 / residual 0, no first LayerNorm.
    # Evidence: Gorishniy 2021 Table 12 + package defaults; our proxy/TabM peak at epoch 3-5 (mild overfit).
    "tf_ftt": dict(ssl=False, floor=[[3, 0.825]], wd=1e-5, wd_excl=True,
                   drop_split=dict(attn=0.2, ffn=0.1, res=0.0), first_prenorm=False),
    # T2 candidates (one change each vs the T1 winner; not launched until T1 is read). Launch with KILL_REF=<T1 winner>
    # REF_WAVE=T1: an arm more than 0.002 below the winner's curve for 2 epochs in a row stops.
    "tf_paper_views": dict(view1_ops=("fc", "ep", "mp"), sup_both=True),   # both views augmented, BCE on both
    "tf_bin": dict(num_enc="bin"),          # Layer 6's Embed(Bin(x)) instead of PLE
    "tf_g8": dict(group_size=8),            # finer numeric tokens (~2x raw-group tokens)
    "tf_corr24": dict(grouping="corr24"),   # raw tokens = correlation clusters (eda_tokens.py, K1 fit window): 39 raw
                                            # tokens = same budget as chunk16 (37), within-token |rho| 0.651 vs 0.503
    "tf_corr74": dict(grouping="corr74"),   # 83 raw tokens, |rho| 0.799 (~+46 tokens: ~1.6x attention cost)
    "tf_nodrift": dict(drop_cols=DRIFT_DEAD),   # 34 cols: early-vs-late drift > 0.1 AND |AUC-0.5| < 0.03
    "tf_a8": dict(alpha=0.8),               # less contrastive weight
    "tf_cnorm": dict(con_norm=True),
    # Greedy step 2 (after the 4-fold champion is set): Layer 6 joint SSL -> finetune ON TOP of the champion, with the
    # InfoNCE scaled to ~1 at chance (T1 smoke: InfoNCE 8.9 vs BCE 0.20 at batch 4096). Joint phase capped at 10
    # epochs (A10: ~2x a supervised epoch); floors off (the joint phase lags by design, proxy ep1 0.698 -> ep2 0.749).
    "ssl_cn_on_sup": dict(ssl=True, con_norm=True, epochs_joint=10, patience_joint=2, epochs_ft=5, patience_ft=2,
                          floor=()),
    "ssl_cn_on_ftt": dict(ssl=True, con_norm=True, epochs_joint=10, patience_joint=2, epochs_ft=5, patience_ft=2,
                          floor=(), wd=1e-5, wd_excl=True, drop_split=dict(attn=0.2, ffn=0.1, res=0.0),
                          first_prenorm=False),        # InfoNCE scaled to ~1 at chance: proxy joint ep1 BCE 0.197 vs InfoNCE 5.73
    "tf_tau05": dict(tau=0.5),
    "tf_small": dict(layers=4, d=96, ff=192, heads=6),
}
# Greedy step 3+ (2026-11-24): one change each vs the 4-fold champion tf_sup (0.83672). SSL (ssl_cn_on_sup) lost the
# K3 screen (0.83728 vs 0.83772) and is not run on 4 folds.
SUP = dict(CONFIGS["tf_sup"])
CONFIGS.update({
    "tf_sup_s1": dict(SUP, seeds=[1]),                          # seed-noise reference (same config, seed 1)
    "sup_corr24": dict(SUP, grouping="corr24"),                 # correlation-cluster raw tokens (|rho| 0.651 vs 0.503)
    "sup_nodrift": dict(SUP, drop_cols=DRIFT_DEAD),             # drop 34 drifting, label-dead columns
    # 2026-11-24 EDA: 2-seed average +0.0010 on K3 (seed corr 0.978), residual probe +0.00009 -> variance, not missing
    # signal, is the gap to TabM. Screens are now judged on 2 seeds vs the champion's 2-seed K3 0.83893.
    "tf_sup_2s": dict(SUP, seeds=[0, 1]),                       # champion, 2 seeds (4-fold reference)
    "sup_k8": dict(SUP, seeds=[0, 1], n_cls=8),                 # 8 CLS readouts + heads, mean prob (internal ensemble)
    "sup_ptffn": dict(SUP, seeds=[0, 1], ptffn=True),           # RankMixer per-token FFN (arXiv 2507.15551)
    # 2026-11-24 results: sup_k8 K3 2-seed 0.83910 (+0.00017, noise), sup_ptffn 0.83839 (-0.00054, overfits at ep 3).
    # Champion 2-seed 4-fold 0.83803 (+0.00114 over 1 seed, 4/4). Seeds are the lever; challengers target fit quality.
    "tf_sup_s23": dict(SUP, seeds=[2, 3]),                      # champion seeds 2-3 (4-seed OOF)
    "sup_drop2": dict(SUP, seeds=[0, 1], dropout=0.2),          # more regularisation (mild overfit after ep 5-6)
    # sup_drop2 K3 2-seed 0.83898 (+0.00005, noise): regularisation-insensitive plateau -> more seeds
    "tf_sup_s45": dict(SUP, seeds=[4, 5]),                      # champion seeds 4-5 (6-seed OOF with s23)
    # big swing (Siddhant OK, 24 Nov): TabM-mini on tokens, k=4 members on one shared transformer (4x compute per
    # seed -> judged against the champion's 4-seed K3 0.83959 at equal compute); accum 4 keeps peak memory at k=1's
    "sup_be4": dict(SUP, seeds=[0], be_k=4, accum=4, max_minutes=60, kill_margin=0.003, kill_after=3),
    "sup_be4_s1": dict(SUP, seeds=[1], be_k=4, accum=4, max_minutes=60, kill_margin=0.003, kill_after=3),
    # architecture screens, single seed 0 on K3 (Siddhant: "dont worry about seeds, improve the architecture");
    # champion single-seed K3: mean 0.83806, sd 0.00024 (n 6) -> real above ~0.8386
    "sup_aug5": dict(SUP, seeds=[0], sup_aug=0.5),              # Layer 6 "+augmentation": token masking, half the rows
    "sup_lr6": dict(SUP, seeds=[0], lr=6e-4),                   # 2x peak LR (batch 4096; lower LR is dead)
    "sup_df16": dict(SUP, seeds=[0], d_f=16),                   # wider per-column PLE code (16 cols x 16 -> d 128)
    "sup_g8": dict(SUP, seeds=[0], group_size=8),               # finer tokens (Layer 6: one token per feature)
    "sup_nocross": dict(SUP, seeds=[0], drop_cols=[r"re:(dot|cos|lat)_\d+_\d+$"]),   # no hand-made user x video
                                                                # crosses: attention must learn them from the 14 vector tokens
    # T7: sup_lr6 K3 0.83865 (+0.00093 vs seed 0); next screens build on it (greedy), seed 0, K3
    "lr6_lr10": dict(SUP, seeds=[0], lr=1e-3),                  # push the LR direction further
    "lr6_drop2": dict(SUP, seeds=[0], lr=6e-4, dropout=0.2),    # lr6 overfits sharply after its peak: regularise
    "lr6_aug5": dict(SUP, seeds=[0], lr=6e-4, sup_aug=0.5),
    # cosine horizon = epochs_sup: with lr 6e-4 / 1e-3 the peak is at epoch 4-5 while the 12-epoch cosine still sits at
    # ~65% of peak LR there; a 6-epoch horizon anneals to 5% around the peak (patience 2 -> at most 6 epochs)
    "lr6_cos6": dict(SUP, seeds=[0], lr=6e-4, epochs_sup=6),
    "lr10_cos6": dict(SUP, seeds=[0], lr=1e-3, epochs_sup=6),
})

# merge (2026-11-24, Siddhant asked for full-train fits): tf_sup on all train rows, fixed 6 epochs = median best epoch
# of the 24 champion fold runs (sup@5..7 across K1/V1/K3/V2, seeds 0-5; stable across fold sizes, so no size scaling).
CONFIGS["tf_sup_full"] = dict(CONFIGS["tf_sup"], final_sup=6)
