# Blend path: DCN-v2 champion x nn-pipeline TabM (c5)

_Claimed by Muse 2026-11-24 ~12:00 IST, at Siddhant's order: "blend
the DCN and TabM together and iterate on them together — 20
iterations." Preceded by DREAM_PASS_20261124.md in this folder._

## Goal

Raise the combined score of the DCN-v2 path champion and nn-pipeline's
TabM champion (c5) above c5 alone, on the shared walk-forward fold
contract, with the hive keep rule. Nothing is submitted (Kaggle ban);
a winning blend ends as prepared OOFs + test predictions for Siddhant.

## The two legs

- **c5 (TabM)** — delivered fold OOFs, sha256-verified against
  `out/nn/deliver/MANIFEST.json` on the Lenovo: K1 0.83848, V1 0.83882,
  K3 0.84030, V2 0.84034 (mean 0.83949). Files: `preds/c5_<fold>_va.npy`.
  c5 = TabM k32 x 3x512, PLE 32 bins, seeds [0,1] at fixed epoch 4.
  Its test preds (c5_full_s8_test.npy) were not yet in deliver/ at
  claim time; needed only for the final test blend.
- **DCN (this path trains it)** — DCN-v2 champion recipe as a
  deep-only MLP: hidden 128, dropout 0.1, lr 0.001, batch 1024,
  epochs 8, crosses on, standardised numerics + embedding geometry
  surface (train_fold.py). Never trained above 150k rows before;
  fold fits are 600k-1.15M rows.

## Fold contract (nn-pipeline's, do not fork)

| Fold | fit rows | valid rows |
|---|---|---|
| K1 | [0, 600k) | [600k, 1,537,638) |
| V1 | [0, 800k) | [800k, 1,537,638) |
| K3 | [0, 1.0M) | [1.0M, 1,537,638) |
| V2 | [0, 1.15M) | [1.15M, 1,537,638) |

All statistics fit-window only; predictions row-independent;
probability/logit averaging only (no rank transforms); no request_id.

## Discipline

- **Keep rule (adoption):** mean paired Δ vs c5 solo >= +0.0003 over
  the 4 folds AND >= 3/4 folds up. V2-only results are screens
  (candidates), never adoptions — V2 sign-agrees with the 4-fold
  verdict 14/15 times in nn-pipeline's measurements.
- **Headline blend = equal-weight logit average** (no fitted
  parameters). Weight grids are diagnostics; a fitted weight is only
  adopted when fitted on other folds and applied held-out.
- One change per iteration vs the current blend champion. Champion =
  best 4-fold mean blend AUC (screens tracked separately).
- Compute caps: CPU only on the HP for fold training (TORCH_THREADS=4,
  one training at a time); VM for evaluation + bookkeeping only.
  Modal/Kaggle untouched by this path.
- Memory pre-flight (train_fold.py): fit matrix fit_end x ~724 x 4B
  (V2 3.3 GB) + valid matrix (K1 2.7 GB) + loader chunk; peak ~5.5 GB
  worst fold — fits the HP's 11.7 GB; do NOT run fold training on the
  VM (6 GB) or the Lenovo (light work only).

## Machines / layout

- VM folder (canonical for this path's small files):
  ~/workspace/sharechat-dayone/blend-files/work/blend/
- HP clone folder (training): C:\Users\siddh\Downloads\ML-Competitions\
  sharechat-recsys\work\blend\ — mirror smoke.py, train_fold.py,
  blend_eval.py and preds/c5_*.npy there before first launch; HP data
  at ..\..\data\sharechat\train.parquet relative to the clone root.
  HP launches via Win32_Process Create chain scripts (pattern:
  hp-chain5.ps1 / hp-dcnv2-chain.ps1 in the retrieval folder copies),
  logs to work\blend\logs\. HP results: results.jsonl in the HP blend
  folder; preds copied back to the VM folder for evaluation.
- HP host keys rotate on reboot: ssh-keygen -R <tailscale-ip> and
  -o StrictHostKeyChecking=accept-new on each new session.

## Iteration plan (greedy; adapt to results, one change at a time)

1. it1 — DCN champion seed 0 on V2 (screen fold). Solo, corr vs c5,
   equal-weight blends. This answers the path's core question.
2. it2 — DCN seed 1 on V2; 2-seed bag screen.
3. it3 — winning DCN form on K1/V1/K3 (seeds 0,1): first 4-fold verdict.
4. it4 — weight transfer: fit w on K1+V1+K3, apply to V2 (and rotate).
5. it5 — DCN epochs 6 vs 8 on V2.
6. it6 — DCN hidden 256 on V2.
7. it7 — DCN crosses-off leg on V2 (decorrelation probe: solo will
   drop, correlation may drop more).
8. it8 — winner variant to 4 folds.
9. it9 — 4-seed DCN bag on 4 folds.
10. it10 — prob vs logit, final rule comparison on 4 folds.
11. it11+ — remaining screens (dropout 0.2, lr 0.002, parallel-mode
    DCN, bag-of-variants), confirmations, extra seeds — always
    chasing the largest measured deficit (solo strength vs
    correlation), never both at once.
12. it20 — wrap-up: LESSONS.md + DREAM_PASS_FINAL.md in this folder;
    if the blend clears the keep rule, also prepare the deliverable:
    DCN full-train refit at the champion's median best epoch, DCN
    test preds, and the blended test file (needs c5_full_s8_test.npy
    from nn-pipeline's deliver/ — fetch if present, else note it).

## Protocol correction — epoch selection (2026-11-24 13:40, Muse, after Claude Code's review)

Claude Code is right: every DCN fold run so far (it1–it3) saved the BEST
epoch on the fold's valid rows — the same rows the blend is scored on —
while c5's delivered preds are fixed-epoch (E4, no selection). The
comparison was asymmetric, and the flaw is inherited from both parent
paths' sandbox protocol.

Measured size, from the recorded val_auc_hist of the 8 fold runs: the
curves plateau from epoch ~4; best-of-plateau minus fixed epoch 5 is
0 to +0.0007 per run, mean ≈ +0.0002 on the DCN solo. Consequences:
- DCN solos (bag mean 0.83489) are overstated by ~+0.0002.
- The equal-weight verdicts (4-fold Δ −0.00049) are much larger than the
  bias: unchanged.
- it4's keep-rule pass (held-out Δ +0.00030) is the SAME order as the
  bias on the leg — it does not stand until re-measured on fixed-epoch
  preds.

Fix: train_fold.py now supports `--take-epoch N` (fixed-epoch protocol:
train N+1 epochs, save epoch N's preds, no selection on the scored
rows; the results line records epoch_protocol + both fixed and oracle
AUCs). PLAN AMENDMENT, pre-empting plan items 6+:
- The NEXT training iteration is the fixed-epoch confirmation: all 4
  folds × seeds 0,1 with `--take-epoch 5` (epoch 5 = modal best epoch
  of it1–it3, on the plateau of every run), one HP chain, normal it<N>
  tags. Then re-run the it3 equal-weight evaluation AND the it4
  weight-transfer evaluation on the fixed-epoch preds (bag the 2 seeds
  per fold first). The blend verdict is re-issued from those numbers
  only; it4's borderline pass is suspended until then.
- All future DCN legs use --take-epoch. Oracle (best-epoch) runs are
  screens at best and never feed a verdict.
- Retroactive note for the closed sandbox paths (retrieval, dcnv2):
  their absolute numbers are oracle-epoch too; their paired verdicts
  (same protocol on both sides of every comparison) stand.

## Iteration log

_(grinder appends one line per iteration: tag, change, numbers, verdict)_

- it1 — DCN champion seed 0 on V2 (screen): solo 0.83536 vs c5 0.84034, pearson 0.9624 / spearman 0.9755, blend_logit_eq 0.83962 (Δ −0.00072), blend_prob_eq 0.83974 (Δ −0.00060), best-w 0.15 → 0.84052 (Δ +0.00018, diagnostic only). Verdict: SCREEN NEGATIVE for equal-weight — high correlation + 0.005 solo gap means equal weight drags c5 down; a small DCN weight may help. Dream-pass note: solo strength is the deficit to chase first (seed bag next per plan), not decorrelation yet.
- it2 — DCN seed 1 on V2 + 2-seed bag (screen): seed1 solo 0.83507, pearson 0.9555, blend_logit_eq 0.83961 (Δ −0.00073); bag solo 0.83586, pearson 0.9636 / spearman 0.9767, blend_logit_eq 0.83979 (Δ −0.00055), blend_prob_eq 0.83994 (Δ −0.00040), best-w 0.15 → 0.84056 (Δ +0.00022, diagnostic only). Verdict: SCREEN NEGATIVE for equal-weight — bagging lifts DCN solo +0.0005 over best single but correlation rises too, so equal-weight still drags c5 down. Dream-pass note: seed bag helps solo marginally; the 4-fold verdict (it3) is still needed to test weight transfer, and solo-strength variants (epochs/hidden) remain the larger lever.
- it3 — DCN champion seeds 0,1 on K1/V1/K3 + V2 bag (it1/it2), first 4-fold verdict: DCN bag solos K1 0.83355, V1 0.83409, K3 0.83604, V2 0.83586 (mean 0.83489 vs c5 0.83948), pearson 0.9541–0.9636, blend_logit_eq mean 0.83900 (Δ −0.00049, 0/4 folds up), blend_prob_eq mean 0.83917 (Δ −0.00032, 0/4 up), per-fold best-w consistently 0.20 (diagnostic Δ +0.00022..+0.00038). Verdict: 4-FOLD NEGATIVE for equal-weight — fails keep rule on every fold. Dream-pass note: equal weight is dead; the consistent w≈0.20 optimum across all folds makes weight transfer (it4) the live question, not more equal-weight variants.
- it4 — Weight transfer (evaluation-only, VM): w fitted on other 3 folds (grid 0.05, mean-AUC), applied held-out, rotated over all 4 folds. Every rotation chose w=0.20 (logit and prob). Held-out Δ logit: K1 +0.00038, V1 +0.00032, K3 +0.00026, V2 +0.00022 (mean +0.00030, 4/4 folds up, mean blend 0.83978); prob essentially identical (mean +0.00030). Verdict: BORDERLINE KEEP — meets keep rule exactly at the +0.0003 threshold (rounded) with 4/4 folds up; w=0.20 logit blend is the new blend champion, but the margin is thin, so solo-strength gains (it5+) that raise the transferable gain matter more than further weight tuning. [SUSPENDED by the 13:40 protocol correction above until re-measured on fixed-epoch preds in it6.]
- it5 — DCN epochs 6 vs 8 on V2, seed 0 (screen; launched 13:26, before the protocol correction landed): solo 0.83575 (best single-seed V2 so far, +0.00039 vs it1's 8-epoch 0.83536; its best epoch was 5 anyway), pearson 0.9630 / spearman 0.9765, blend_logit_eq 0.83970 (Δ −0.00063), blend_prob_eq 0.83993 (Δ −0.00040), best-w 0.15 → 0.84055 (diagnostic). Verdict: SCREEN NEGATIVE for equal-weight — epochs 6 ≈ 8, no solo-strength lever here. Dream-pass note: epoch count is closed; the fixed-epoch confirmation (it6, per protocol correction) is now the gating measurement before any further variant screens.
- it6 — Fixed-epoch confirmation (--take-epoch 5, seeds 0,1, all 4 folds; HP chain 13:39–14:12 IST, collected + evaluated 14:17 wake): fixed-epoch DCN bag solos K1 0.83384, V1 0.83436, K3 0.83625, V2 0.83608 (mean 0.83513 vs c5 0.83948), pearson 0.9575–0.9660, blend_logit_eq mean 0.83903 (Δ −0.00045, 0/4 folds up), blend_prob_eq mean 0.83920 (Δ −0.00029, 0/4 up). Weight transfer re-run (tag it6wt): every rotation again chose w=0.20; held-out Δ logit K1 +0.00040, V1 +0.00027, K3 +0.00027, V2 +0.00019 (mean +0.00028, 4/4 up), prob mean +0.00029, mean blend 0.83977. Verdict: equal-weight 4-FOLD NEGATIVE stands on clean protocol; it4's borderline keep DOES NOT STAND — transfer gain is +0.00028, just under the +0.0003 keep threshold (4/4 folds up, so direction is real but sub-threshold). w=0.20 remains the diagnostic champion form, not an adopted blend. Dream-pass note: with the protocol now clean, solo strength is still the deficit (DCN bag −0.00435 vs c5); next screen is capacity (hidden 256, it7) under fixed-epoch protocol, not more weight tuning.
- it7 — DCN hidden 256 on V2, seed 0, --take-epoch 5 (screen, one change vs champion hidden 128): solo 0.83527 (vs fixed-epoch hidden-128 V2 s0 0.83575 / bag 0.83608), pearson 0.9570 / spearman 0.9759, blend_logit_eq 0.83957 (Δ −0.00077), blend_prob_eq 0.83982 (Δ −0.00051), best-w 0.15 → 0.84053 (diagnostic). Verdict: SCREEN NEGATIVE — capacity up lowers solo and does not decorrelate enough; hidden 256 closed. Dream-pass note: solo strength is not a capacity problem at 128; next probe is decorrelation via crosses-off (it8), accepting a solo drop only if correlation falls materially.
- it8 — DCN crosses-off on V2, seed 0, hidden 128, --take-epoch 5 (screen, one change vs champion: --no-crosses): solo 0.82945 (vs fixed-epoch hidden-128 crosses-on V2 s0 0.83575 / bag 0.83608), pearson 0.9264 / spearman 0.9628 (down from ~0.96/0.977 — decorrelation worked), blend_logit_eq 0.83818 (Δ −0.00216), blend_prob_eq 0.83846 (Δ −0.00188), best-w 0.10 → 0.84046 (diagnostic Δ +0.00012, worse than the crosses-on w=0.20 transfer). Verdict: SCREEN NEGATIVE — crosses-off closed; the solo drop (−0.0063) overwhelms the correlation gain, confirming never buy decorrelation at the cost of leg strength. Dream-pass note: both capacity (it7) and decorrelation-by-amputation (it8) are dead; solo strength must come from regularisation/optimisation — next screen is dropout 0.2 (it9), then lr.
- it9 — DCN dropout 0.2 on V2, seed 0, hidden 128, crosses on, --take-epoch 5 (screen, one change vs champion: dropout 0.1→0.2): solo 0.83604 (vs fixed-epoch champion s0 0.83575, +0.00029; ≈ 2-seed bag 0.83608), pearson 0.9673 / spearman 0.9778, blend_logit_eq 0.83972 (Δ −0.00062), blend_prob_eq 0.83990 (Δ −0.00044), best-w 0.15–0.20 → 0.84052 (diagnostic). Verdict: SCREEN NEGATIVE for equal-weight — dropout 0.2 lifts single-seed solo marginally but correlation rises too, so no blend gain; not promoted. Dream-pass note: regularisation via dropout is not the solo-strength lever either; next screen is optimisation — lr 0.002 (it10).
- it10 — DCN lr 0.002 on V2, seed 0, hidden 128, dropout 0.1, crosses on, --take-epoch 5 (screen, one change vs champion: lr 0.001→0.002): solo 0.83536 (vs fixed-epoch champion s0 0.83575 / bag 0.83608), pearson 0.9606 / spearman 0.9758, blend_logit_eq 0.83960 (Δ −0.00074), blend_prob_eq 0.83979 (Δ −0.00055), best-w 0.15 → 0.84052 (diagnostic). Verdict: SCREEN NEGATIVE — lr 0.002 closed; no solo-strength lever found in any screen (it7 hidden, it8 crosses-off, it9 dropout, it10 lr all negative). Per the 15:04 redirection the config-screen programme is CANCELLED; no new screens will be launched. This path now builds the merge-entry package (steps b–d below).
- package-b — it6 fixed-epoch fold preds for the merge (2026-11-24 ~15:40 IST): per-fold files dcn_<fold>_it6fix_s0.npy / _s1.npy (copies of preds/dcn_<fold>_it6s{0,1}.npy) plus dcn_<fold>_it6fix_bag.npy (2-seed logit-space average, computed on the VM). Every file's length verified equal to the matching preds/c5_<fold>_va.npy length (K1 937638, V1 737638, K3 537638, V2 387638). sha256: K1 s0 487cc2c4226a9bd66b37ec369b0edc5917ed1ffb85e9b3e693b2f5e394d5deb3, s1 adbd7da59eca869e0e19cbd3eee07b1662a4099f0f4945132d8ef5e0f6a05224, bag b1cd20f1c512f8e783a38e797a4f19078ca71d9680792e8fcfd429013071432e; V1 s0 aa647d005e7b6e434240a24ef5198ae48564d06abb04a2827a8a0546ad70af29, s1 a97f8c882b81fd5c94fe8dec9358c2e194f1cf2d006852d219d0cd87673abdaa, bag b9b8eeda1de48e7af34eb5209de09598d56d90729e953e388d85f3484cd960af; K3 s0 22ccd88fc896fc68b780c548c693f60c14e5fe0c4b04fc4ac673496891ed8ece, s1 471ca46b23a473c5288732e164d4cabc1ce663b0e8af026057067e538413d996, bag 0b6605e93f7dd573aecc063830fe1017476071086737dff81c7ef7b9a4eb97b4; V2 s0 82566114bc4f1e78d424d1d01d8aa2bcc8852e05456b081abbe239ef258c15e8, s1 af9c86476722ae76b9517d83008420c490140e9545f1c62006208dd22652e38d, bag 0e309c05178899d7ca3ffa70e49707f59222f44b53892bb4a181ced845b9f8e6. Delivery to the Lenovo out/blend/: direct scp truncates at ~0.5–0.8 MB through the proxy, so files were delivered as 400 KB chunks (84 chunks, 14 needed one retry round) and reassembled on the Lenovo; all 12 files' sha256 verified there match the VM hashes above exactly. Step (b) COMPLETE 2026-11-24 ~16:05 IST.
- package-c — full-train fit + test preds (launched 2026-11-24 15:26 IST): train_full.py written in WORKDIR (minimal extension of train_fold.py; identical champion recipe/pipeline, fit on all 1,537,638 train rows, 6 epochs, epoch-5 state, no valid split; test predicted in 300k chunks standardised with full-train stats only; test loader mirrors smoke.load_smoke_frame minus the label and minus the test-only `id` column — verified both assemble to 724 dims). Decision (logged per spec): the HP already holds test.parquet in its clone's data\sharechat\, so train_full.py reads train and test from the HP clone — no VM→HP test transfer needed. HP chain hp-blend-chain-full.ps1 (TORCH_THREADS=4, seeds 0 then 1 sequential, logs work\blend\logs\full_s{0,1}.log) launched via Win32_Process Create PID 10660; verified python running and full_s0 log advancing ([fit] loaded 400000/1537638) before ending the wake. Next wake: collect both seeds' test preds, logit-average, build out/dcn_full_test.csv, deliver to Lenovo out/merge/test/dcn.csv.
- package-c progress (2026-11-24 15:37 wake): seed 0 finished on the HP (351s, all 6 epochs + full test prediction) and its preds were collected to the VM preds/dcn_full_full_s0.npy — verified 1,037,090 rows, 0 NaNs, range [6.2e-20, 0.7765], mean 0.04981, sha256 921028b84623576427663adc2647ae0436a730e33e45723991fd286521e1c46b. Seed 1 was still running at the check (epochs complete, test prediction in progress; chain PID 10660 alive). Next wake: collect seed 1, logit-average, build and deliver the CSV.
- package-c COMPLETE (2026-11-24 ~16:35 IST): seed 1 finished on the HP (352s; HP results_full.jsonl lines for full_s0/full_s1 merged into the VM results_full.jsonl). Seed 1 preds collected to VM preds/dcn_full_full_s1.npy — verified 1,037,090 rows, 0 NaNs, range [1.7e-22, 0.8415], mean 0.04804, sha256 4267404fd7e4ff6f781270c2768e9852a16716136cd6d143d0fb10411b216a97. Two seeds logit-averaged on the VM; submission CSV built at WORKDIR out/dcn_full_test.csv (id,watched; ids from test.parquet in order; 1,037,090 rows, 0 NaNs, values in [0,1], mean 0.04882), sha256 c71f829efc5fec1dcc1b68d9d7013c1d02c97180970e457385b2e5adc1a0fbc5, 28,736,323 bytes. Delivered to the Lenovo at out/merge/test/dcn.csv as 72 x 400 KB chunks (one chunk, chunk_ay, arrived 0 bytes and was resent); reassembled on the Lenovo and verified there: size 28,736,323, sha256 identical to the VM. Step (c) COMPLETE.
- merge-entry package delivered (2026-11-24, final): package contents — (b) fold preds in Lenovo out/blend/: dcn_<fold>_it6fix_s0.npy / _s1.npy / _bag.npy for K1/V1/K3/V2, 12 files, sha256 listed in the package-b entry above and verified on the Lenovo; (c) test preds in Lenovo out/merge/test/dcn.csv, sha256 c71f829efc5fec1dcc1b68d9d7013c1d02c97180970e457385b2e5adc1a0fbc5, size 28,736,323, verified on the Lenovo; VM originals: WORKDIR preds/dcn_full_full_s0.npy (sha256 921028b84623576427663adc2647ae0436a730e33e45723991fd286521e1c46b), preds/dcn_full_full_s1.npy (sha256 4267404fd7e4ff6f781270c2768e9852a16716136cd6d143d0fb10411b216a97), out/dcn_full_test.csv (same sha256 as the Lenovo copy). Wrap-up docs LESSONS.md and DREAM_PASS_FINAL.md written in WORKDIR: verified verdict — it6 fixed-epoch equal-weight blend Δ −0.00045 (0/4), it6wt transfer +0.00028 (4/4 up) below the +0.0003 keep bar, it7–it10 screens all negative, epoch-selection correction ~+0.0002; the DCN leg (bag solo 0.83513 vs c5 0.83949) enters the merge only if the merge owner's held-out Caruana gain says so. This path launches nothing further.
