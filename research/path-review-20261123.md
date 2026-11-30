# Path review, 2026-11-23 evening: what each path built, ran, and taught us

_Claude Code. Read-only code review of every path folder plus sid/, done by 5
parallel read-only reviewers. I re-checked the load-bearing claims myself; those
are marked **[verified]**. Others come from the review reports and are marked
(review). Nothing was trained or edited. Read this before claiming work, so the
mistakes below are not repeated._

## 0. TL;DR

| Path | Folder | Best verified number | Fold scheme | Test preds? | State |
|---|---|---|---|---|---|
| nn-pipeline (TabM) | work/nn-pipeline | **0.83936** 4-fold mean (b32_k32) | walk-forward | **no** (final_fit lost to spend limit) | promising |
| sid XGB | sid/ | **0.83816** 4-fold mean (8d31351f) | walk-forward | **no** (W6 never ran) | human's workspace |
| transformer | work/transformer | none | walk-forward | no | code done, unvalidated |
| gbdt-zoo | work/gbdt-zoo | xgb_f1_a CV 0.83085 | 5-block (leaky) | yes (5-fold mean) | starved |
| cv-pipeline + fe | work/cv, work/fe | FE_F1R_nv CV 0.82077 | 5-block (leaky) | n/a | dead |
| gbdt-baseline | work/gbdt-baseline | public 0.81604; blend 0.81647 | tail-OOT | yes (VM) | dead |
| lenovo-local | work/lenovo-line | OOT 0.82278 (in blend 0.81647) | tail-OOT | yes | dead |
| nn-embeddings | work/nn | OOT 0.82738; blend public 0.80820 | tail-OOT | yes | dead |
| catboost | inside gbdt-zoo | **zero successful runs** | — | no | stale |
| merge, retrieval | — | nothing built | — | — | unclaimed |

**What works (verified CV evidence):**
1. XGBoost with IDs as plain ordinal codes, not LightGBM native categoricals: +0.0104.
2. The 49 user x video embedding crosses on the correct off-diagonal pairs: XGB +0.0061 (4/4 folds); NN engineered block +0.0054.
3. TabM + PLE numerics: best single model, 0.83936.
4. Seed bagging on the high-variance XGB (~80 rounds at eta 0.1): about +0.003.

**What does not work (verified):** honest ID target encoding (−0.013 on LightGBM; nothing in XGB W1 passed); user-ID anything; raw 448 embedding dims once crosses exist; for the NN, ID embeddings, pairwise aux loss, feature corruption, EMA, learned bilinear.

**The two facts that change what we do next:**
1. **No walk-forward model has test predictions.**
2. **No walk-forward model has a public score.**

## 1. Cross-cutting problems found in the code

These hit several paths at once. Each one is a lesson in LESSONS.md.

1. **Early stopping on the scored fold.** Every pipeline picks best_iter / best_epoch on the same rows it reports AUC on:
   - cv_harness.py:428-431 and :447-449
   - zoo2_runner.py:198 and :218
   - sid/sid_xgb_modal.py:575 **[verified]**
   - nn_modal.py:432-433 (review)

   Every absolute number is mildly optimistic. Paired deltas inside one pipeline are mostly fine. Blend weights fit on these predictions inherit the bias.
2. **The NN and transformer blends compare against the wrong XGB.** `XGB_REF = "results/CV/43ac4112__{fold}_va.npy"` is sid's `base` (0.83172), not the champion 8d31351f (0.83816). See nn_modal.py:25 and tf_data.py:12 **[verified]**. Every "NN vs XGB" blend delta reported so far is measured against a leg about 0.0064 weaker than the real one. tf's TABM_REF also points at W2 bins32, not the W3 champion (review).
3. **The 5-block harness folds train on the future.** Fold f trains on all other blocks, earlier and later (cv_harness.py:539 **[verified]**). Fold 0 trains only on future rows; only fold 4 is forward. Everything measured on it is optimistic for a forward test window: all FE verdicts, the zoo, and the OOF pool. Its te_past also gives folds 0-3 future labels (cv_harness.py:306, review).
4. **The zoo-2 test-id file is request_id.** zoo2_runner.py:545-547 reads `request_id` from test.parquet and writes it to work/oof_pool/_raw/oof-pool/test_ids.csv **[verified: header `request_id`; the first two rows have the same value]**.
   - It is the wrong submission key (the key is `id`).
   - It also reads a column the rules say never to touch.
   - research-findings.md section 4.1 pointed at this file; corrected there.
   - Zoo v1's held blend uses the real `id` and is fine **[verified]**.
5. **The submitted model is not the validated model.**
   - NN v1 refit used `max_epochs=max(2, best_ep)` (work/nn/kernel_nn_v1.py:268 **[verified]**) although epoch 1 was best and epoch 2 had already dropped to 0.807 OOT. OneCycle was tied to max_epochs, so the schedule changed too (review).
   - nn-pipeline final_fit trains a fixed 4 epochs on all 1.54M rows, 1.3-2.6x the steps the folds chose (review). Its invariance check only reverses the first 1000 test rows.
   - The transformer's final_fit falls back to 20+6 epochs with a silent 45-min cap (review).
6. **Vocabulary fit on full train, unseen IDs handled differently in CV and test.**
   - cv_harness.py:164 factorizes on all train, so fold-unseen IDs get real codes. Test maps unseen to 0, the "missing" category (review).
   - The old NN did the same with its user table: validation users got trained rows; test users got the padding vector (review).
7. **Leaks hide in label-free features.** v2's freq_* counts were computed over all train including the validation window (kernel_train_v2.py:107-108 **[verified]**); at test time they cover train only (:140-141). This came on top of the TE leak (TE over all train before the split, :101-105, split at :113 **[verified]**). The zoo's F4 rerun fixed both at once, so their shares of the +0.05 OOT inflation cannot be separated.
8. **LOG text drifted from code** (review):
   - LOG says v3 used ff 0.6 and per-embedding null flags; the code has 0.75 and one flag.
   - LOG blames v4 on `j19`; the file lacks `f1`.
   - LOG calls submission CSVs gitignored; work/nn/out*/ and work/lenovo-line/submission_local1.csv (29 MB) are git-tracked.
   - results.md still shows zoo legs as "running".
9. **Modal spend limits stopped 3 workspaces today:** siddhantchaudhary036 (~12:25), modal-acct-a (~16:11, lost NN V2 fold), modal-acct-s (LOG #44: lost 5 W4 configs and the NN final_fit). modal-acct-s also hosts sid/ XGB and the transformer.

## 2. Per path

### nn-pipeline (Claude Code) - promising
- **Built** (nn_modal.py):
  - 581 numerics (f57-59 replaced by exact int64 ages/d58_59, :125-144).
  - Engineered block: 49 dot/cos/latent crosses, 14 norms, counter rates, lag diffs (:167-191).
  - Statistics from a 200k sample of the fit window only (:232-244).
  - PLE + per-feature linear + ReLU; raw embeddings 14x(32->16); 16 categoricals dim 8; IDs off.
  - TabM BatchEnsemble 3x512, mean member BCE, AdamW 1e-3, patience 2, seeds [0,1].
  - Validation preds saved per fold to /vol/nn/results/.
- **Ran:**

  | Wave | Mean | Result |
  |---|---|---|
  | W1 v0 | 3-fold 0.83825 | V2 lost |
  | W2 v0 | 0.83848 | — |
  | W2 bins32 | 0.83903 | +0.00054, 4/4 |
  | W3 b32_k32 | **0.83936** | +0.00034, 4/4 |
  | W4 eng2 | — | −0.00013 |
  | W4 sid TE blocks | — | neutral/negative (rest lost) |

  - Discarded: noeng −0.00537 (the crosses are the edge), corrupt15 −0.00147, bil16 −0.00048, ema −0.00024, pair03 −0.00025, ids −0.00003.
  - Best epochs 3-6, about 2-3.4 min per fold on H100.
- **Artifacts:** validation preds on the (now disabled) modal-acct-s volume; locally only W1 v0 for 3 folds (out/nn/W1). **No test predictions.**
- **Compliance:** clean (review).
- **Next:** relaunch final_fit on a live account; re-point XGB_REF at 8d31351f.

### sid/ XGB (human's workspace) - not a hive path, a merge leg
- **Built** (sid_xgb_modal.py, 785 lines):
  - Train-only vocab cache, `request_id` never read (:63-64).
  - 20 feature blocks; label blocks out-of-block within the fit window, with a leak sentinel (:177-178, :202-203).
  - GPU XGB eta 0.1, depth 8, colsample 0.5, lambda 10, seeds [0,1].
  - Validation preds saved per fold (:632/699).
  - tune (Optuna) and final_fit are defined.
- **Ran:**
  - W0: base 0.83172; 5-seed bagging worth ~+0.003.
  - W1 (IDs: counts, TE, native cats, user, dates): nothing kept.
  - W2: emb_cross +0.0061 (4/4).
  - W3 leave-one-out: dropping raw dims +0.00038.
  - W2b (cos, self, matched hadamard): all negative.
  - Best: **8d31351f = base + emb_cross, raw dims dropped, 636 features, 0.83679 / 0.83720 / 0.83923 / 0.83942, mean 0.83816**.
  - champion.json still says 0bd7c457 (0.83778).
- **Not run:** W4 techniques, W4b regularisation, W5 bagging/low LR, Optuna, W6 final_fit. **No test predictions.**
- **Compliance:** clean. cross_te re-indexes train+test keys with np.unique (:273-274); that computes no statistics, but note it.

### transformer (Claude Code, claimed this evening) - exploring
- **Built:**
  - Copy of nn-pipeline's _prepare.
  - About 80 tokens: CLS, 14 embedding vectors, numeric groups of 16, categoricals.
  - 6-layer pre-norm encoder, d=128.
  - Joint BCE + NT-Xent on corrupted views, then a finetune phase. The ssl=False control exists.
  - Modal app with a 3-way blend grid and final_fit.
  - Pretraining uses fit rows only (tf_train.py:278/295) - compliant.
- **Ran:** a CPU smoke cache was built; no recorded result; no Modal run.
- **Missing:** configs.py, launch.py, collect.py.

### gbdt-zoo (Muse) - starved
- **Built:**
  - v1 forked the harness: full-train refit test preds, inner-OOF TE.
  - Zoo-2 imports cv_harness: 10 views, 34 legs, test = mean of 5 fold models.
  - ensemble.py: top-k average, greedy Caruana, logistic stacking; no rank transforms.
- **Ran:**
  - Zoo-2: xgb_f1_a 0.83085 (best_iter 337-480); lgb_f1_a 0.82048 (reproduces harness A exactly); cat_f1_a failed; 31 legs never ran.
  - v1: 6 LightGBM legs 0.807-0.821, xgb_f3_a 0.81475.
  - Ensemble over LightGBM only: top-2 0.82113. That is 0.0096 below xgb_f1_a alone; XGB legs were never pooled.
- **To join the merge:** splits are hard-coded (zoo2_runner.py:431-435, 549-550). About 30 lines to switch to K1/V1/K3/V2, store per-fold preds, and key test output by `id`. Row order matches sid/ (perm is the identity).
- **Configs likely broken:** lambdarank and rank:pairwise legs have no query groups (zoo2_configs.py:84, :94). A query group would tempt request_id use.

### cv-pipeline + fe (Muse) - dead
- **Built:**
  - Loader, 11 configs, static groups (base, ids native-cat, diagonal geometry, raw dims) and dynamic groups (te_past, regime, block_stats).
  - LightGBM lr .05, 63 leaves.
  - Reproduced Kaggle vs Modal to 1e-4.
- **Ran:** A 0.82048, B 0.82044, 9 FE configs 0.82033-0.82077 (best_iter 49-76 everywhere).
- **Verdict:** the harness is a code library, not a judge. Its folds train on the future, its LightGBM is capped by native ID categoricals, and its geometry uses the wrong pairs. None of the 9 FE verdicts transfers.

### catboost - stale
- Three runs, three failures: seed kwarg; float categoricals; "bad object for id: 2.0".
- The zoo-2 dtype fix (zoo2_runner.py:359-360, `astype` int32) reads correct but has never run.
- Cheapest next step: one cat leg on the walk-forward folds.

### gbdt-baseline, lenovo-local, nn-embeddings (Muse) - dead
- **v1d:** LightGBM, native-cat IDs, diagonal geometry, raw feature1 as a feature, tail cut. Public 0.81604.
- **v2:** + leaky TE/freq (section 1.7). Public 0.79559.
- **v3/v3b:** OOM from a float64 upcast.
- **v3c:** preallocated float32 loader.
- **v4c:** no TE, OOT 0.82174, best_iter 38.
- **local1:** a near-duplicate of v1d (corr 0.982), +0.00043 in blend.
- **NN v1:** residual MLP + 421k-row user table + BPR aux. OOT 0.82738 at epoch 1, refit to 2 epochs. Blend public 0.80820.
  - (review) Why it lost: the refit mismatch (section 1.5); user-table cold start; hot probabilities (std 0.145 vs ~0.06) let it dominate a 50/50 probability average.
- **Reusable:**
  - submit2.py, the RPC flow that works. It needs porting off VM credential paths (submit2:9, kaggle_push:7).
  - fetch_output.py and check_submissions.py.
  - The chunked low-memory loader (lenovo train_local1.py:60-117).

### merge, retrieval - nothing built

## 3. What the merge needs, from this review
1. Test predictions for the two walk-forward legs: sid W6 final_fit and nn final_fit, on live Modal accounts.
2. Validation preds of 8d31351f and b32_k32 pulled off the volumes into out/ before any account dies.
3. One reference: blend against 8d31351f, not 43ac4112.
4. A key check: submissions keyed by test.parquet `id`, in row order, asserted equal to sample_submission ids.
5. Inner early-stopping split or fixed rounds, if absolute numbers are used for weights.
