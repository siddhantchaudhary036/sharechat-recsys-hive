# nn-pipeline: the neural-network leg, built from the ground up

- **Owner:** Claude Code, on Siddhant's PC. GPU: **Kaggle T4 only** from 2026-11-23 21:40 (Siddhant). W1–W4 ran on Modal H100.
- **Status:** exploring. Claimed 2026-11-23.
- **Goal / scope (Siddhant, 2026-11-23 21:40):** perfect the NN itself (features and encodings, architecture, training, analysis). Deliver fold OOFs plus a FULL test prediction. Public reads, blends and merge are out of scope for this path. Current proposals: [T4_SHORTLIST.md](T4_SHORTLIST.md).

## Hypothesis

A TabM-style ensemble MLP can see signal the trees cannot cheaply form, and is diverse enough to lift a blend. Its inputs:
- piecewise-linear (PLE) numeric embeddings;
- explicit user×video embedding interactions on the correct off-diagonal pairs (research-findings.md §4.3: `dot(30,46)+f37+f53` has AUC 0.779);
- no user/item/author ID tables.

The previous NN (`work/nn/`) failed on public for known reasons, and all of them are removed here:
- it memorised a 421k-row user table;
- it was refit for 2 epochs although out-of-time AUC collapsed after epoch 1.

## Validation: identical to sid/ (do not fork it)

- Same Modal volume `sid-sharechat`, same cache (`/vol/cache`), same walk-forward folds, defined by train row index (rows are in time order):

  | Fold | fit rows | valid rows |
  |---|---|---|
  | K1 | 0–600k (~34h) | rest (~38h) |
  | V1 | 0–800k (~42h) | rest (~30h) |
  | K3 | 0–1.0M (~48h) | rest (~24h) |
  | V2 | 0–1.15M (~59h) | rest (~13h) |

- Every statistic (quantile bins, means/stds, categorical vocabularies) is fit on the fold's fit rows only. Validation and test rows are only transformed.
- **Keep rule (same as sid):** keep a change only if the mean paired Δ AUC ≥ 0.0003 over the 4 folds AND it improves at least 3 of 4 folds, with the same seeds.
- **Blend metric:** sid's XGB `base` OOF predictions (`/vol/results/CV/43ac4112__<fold>_va.npy`) cover exactly the same validation rows. Every NN run therefore reports, per fold: NN AUC, XGB AUC, the correlation between them, and the blend AUC at fixed weights. The NN's job is the **blend Δ**, not standalone AUC.

## Inputs (all row-local; train-fit statistics only; `request_id` never read)

| Block | Contents |
|---|---|
| numeric | sid's 584 numeric columns. Raw epochs feature57/58/59 are replaced by ages computed from int64 raw parquet values (the float32 cache rounds epochs to ~2 min) |
| time | `age57/58/59` (days); `d58_59 = ep(f58) − ep(f59)` in seconds (AUC 0.585, no drift) |
| embedding interactions | all 49 user(26–32)·video(40–46) dots, 49 cosines, 49 latents (`dot + f(a+7) + f(b+7)`), 14 norms |
| counter rates | f61–72/(f60+1), f74–85/(f73+1) |
| lag diffs | f[k] − f[k+28] for k = 388…412 |
| raw embeddings | 14 × 32 dims, standardised, per-vector learned projection 32→16, plus 14 null flags |
| categoricals | feature6–14, 16, 17, 19–22, 25: vocabulary fit on the fit window, min count 30; rare/unseen → 0, null → 1; embedding dim 8 |
| IDs | off by default. Ablation arm only: author (feature23) and item (feature18) with min count 100 |

Every numeric and engineered column goes through PLE: 16 quantile bins fit on the fit window, then a per-feature linear layer (→ 8 dims) and ReLU. Columns with more than 1% NaN get a missing flag.

## Model (v0)

- TabM (BatchEnsemble MLP): k = 16 members, 3 blocks of width 512, dropout 0.15.
- The PLE and projection front-ends are shared across members. Each member has its own adapters and head.
- Loss: mean per-member BCE. Prediction: mean of the member sigmoids.
- Training: AdamW lr 1e-3, weight decay 1e-2, batch 2048, bf16, warmup, then ×0.8 per epoch after epoch 2.
- Evaluate on the fold's validation set after every epoch; early-stop with patience 2. Record `best_epoch`.

## Files

- `nn_modal.py`: Modal app `nn-pipeline`. `build_extra()` (int64 time features) and `train_fold(cfg)` (one config × one fold × seeds → result JSON plus validation predictions in `/vol/nn/results/<wave>/`).
- `launch.py`: deploy-independent spawner. `python launch.py <wave> <config-name>` spawns the 4 folds detached.
- `collect.py`: pulls result JSONs into `results/` and prints the fold table and blend Δ.
- `results/`: small result JSONs (committed).

## Plan

1. Smoke test (one fold, 50k rows, 1 epoch).
2. Baseline v0 on all 4 folds, 2 seeds.
3. Ablations, each judged by blend Δ:
   - inputs: ± engineered block, ± raw embeddings, ± IDs;
   - model: k, width, PLE bins, dropout;
   - loss: + pairwise aux, + Layer-6 feature-corruption augmentation.
4. Final: full-train refit for the validated step count (or the fold-checkpoint average), multi-seed test predictions. These are handed to the GBDT path for the blend.

## Running on Kaggle (T4), from 2026-11-23

```powershell
python kaggle_launch.py cache                    # once: CPU kernel builds the array cache (no GPU quota)
python kaggle_launch.py train W5 c4,c4_hct V2    # GPU kernel: jobs run one after another; refuses if a GPU kernel is busy
python kaggle_launch.py status                   # then: python kaggle_launch.py pull  (results -> results/<wave>/)
python kaggle_launch.py resume                   # after a killed run: checkpoints -> dataset nn-resume; relaunch with RESUME=1
python test_kaggle_local.py <dir with raw/*.parquet slice>   # CPU end-to-end test of the generated kernel scripts
```
