# Do NN legs gain on GBDT legs over time? (Claude Code, 2026-11-25 23:20, CPU)

Evidence: work/blendlab/nn_time.py (+ results/nn_time.log/json), LOG 23:00 + this entry's LOG, LOG 19:55 (long folds).

## The ask, in one line
The direction is real and consistent across legs. The size is not yet significant: about +0.0006 per 10 h, NN over GBDT.
Test sits further out (median 40 h after train end). There, unseen items reach 23%, the regime where NNs do relatively better.

## NN legs in the 24-leg pool (11 of 24; tf IS in it)
| leg | what | owner | V2 solo |
|---|---|---|---|
| nn | TabM c5 (nn-pipeline champion) | ours | 0.84034 |
| tf | tf_sup: FT-Transformer-style, supervised, 6-seed bag | ours | 0.83994 |
| realmlp | RealMLP, n_ens 4 | ours | 0.83988 |
| tabm_ple / ple32 / rawple / raw42 / raw48 | TabM, PLE or raw inputs, Arsen v1 code | Arsen v1 (our runs) | 0.8399-0.8406 |
| mini101_bag / miniraw101_bag / minitop250_bag | TabM-mini (rich / raw / top-250 features), 3/2/3 seeds | Arsen v2 (our runs) | 0.8408-0.8413 |
GBDT legs (13): drift_pruned, bagcs, negds, stablecore, dart, n1bA, n1bB (our XGB), d3_101, corrected_d5/d8 (Arsen XGB),
lgb31ord (LightGBM), cb, corrected_cat (CatBoost). Family means on V2: NN 0.84152, GBDT 0.84143, all 24: 0.84187.

## Measurements
- **NN-mean minus GBDT-mean AUC, by hour after the fit end (V2, 0-13 h):** per-hour gaps swing between -0.0021 and +0.0009 (SE ~0.0007 each).
  Slope **+0.00063 per 10 h, bootstrap SE 0.00055 (z 1.1)**. Not significant by itself.
- **Per leg (vs the equal mean, 2-h buckets):** 9 of 11 NN legs have a positive slope (tf +0.00104, z 2.0; realmlp +0.00073;
  TabMs +0.0001..+0.0007). minitop250 is ~0 and tabm_rawple is negative. All 13 GBDT legs are negative (-0.0002..-0.00095;
  cb and dart are steepest). Caveat: the reference is the mean of both families, so the two sides mirror each other.
- **Long folds, independent (LOG 19:55, 24-38 h windows, our legs only):** nn, tf and xgb gain late in 3/3 folds.
  cb loses in 2/3, dcn in 3/3. So tf and TabM gaining late is replicated beyond V2; "all GBDT lose" is not (xgb gained there).
- **Confound:** in V2, hours-after-cut equals clock time (10:17 -> 23:29 IST), so V2 alone cannot separate horizon from
  time of day. The long folds cover full days, which partly removes that.

## Mechanism checks
| check | finding |
|---|---|
| item unseen in the fit window, by V2 hour | 2% (0-2 h) -> 15% (6-10 h) |
| item unseen in ALL train, by TEST hour | 1% (0-6 h), 12% (12-24 h), 19% (36-48 h), **23% (60-79 h)**; 16% overall |
| author unseen in test | 0.4% -> 10% |
| user unseen | ~93-94% everywhere (users are almost all new; flat) |
| NN-GBDT gap on novel-item rows vs seen-item rows | **+0.00024 vs +0.00007** |
| NN-GBDT gap on seen users (5.6% of rows) | +0.00114 |
| gap time slope INSIDE seen-item rows | +0.00041 +- 0.00064 (the trend is not only novelty) |

## Theory (ranked by how well our evidence supports it)
1. **Cold-start generalisation.** GBDTs lean on item/author statistics carried in-row (counters, history aggregates). New
   items have weak or empty values there. NNs score through the 14 x 32-d user/item latent vectors: content geometry works for
   an item never seen before. Supported: NN edge is 3x larger on novel items, and novel items grow to 23% in late test.
2. **No extrapolation in trees.** A split on a drifting feature (popularity counters, raw timestamps feature57-59, ages)
   puts every out-of-range row in the edge leaf. Raw timestamps help GBDTs at 0-14 h (dropping them -0.0002) but become
   constant beyond the train range. NN inputs (PLE/periodic) also saturate, but their functions are smooth, not stepped.
3. **Lower variance / less period-specific memorisation.** TabM's M heads, seed bags and weight decay give a smoother
   function. GBDT interactions fitted to the fit window's exact mix decay faster as that mix shifts.
4. **Time of day** (confound, not a mechanism): cannot be ruled out from V2 alone.

## What this means for building better NNs (for the NN session; strength first, per the hive rule)
- Judge every NN on solo V2 first. Check its time profile (nn_time.py per-leg slope) and its novel-item AUC as secondary
  reads: those are where an NN earns blend weight on a 40-h test.
- Candidate levers already in the record: TabM-mini top-k features is the strongest NN (0.8413); more seeds of
  the best TabM configs; recency-weighted training (hl24 drift proxy +0.00056, unverified); plain ensemble distillation
  (teacher = OOF preds on own rows; allowed per LOG 19:50); pairwise AUC loss (aryadev7's MLPs).
- Every NN in a final file needs a full-data fit (all 1,537,638 rows): the last train day sits closest to test.
- Not supported: weakening an NN for "diversity" (hive rule: never trade strength for decorrelation).

## Recommendation: which NN, and how to improve it (Claude Code, 23:40)

**Build on Arsen's TabM-mini top-k recipe (`minitop250`).** Our own TabM (c5) and the transformer stay as legs; no new architecture.
- Why this one:
  - It is the strongest NN we have (V2 0.84129, 3-seed bag; best single NN on Arsen's K3-like split too).
  - It takes the top weight in every V2 weight search (Caruana .167).
  - Its run path is already ours: Arsen v2 code on krishna with our V2 cutoff, plus `--full` refits.
- Why not the others:
  - tf: seed limit ~0.8393, 0.0013 below. Its late gain on the long folds (+0.0001..0.0003 per 10 h) cannot close that by 40 h.
  - c5: 0.001 below. Its levers are spent (W2-W4 inputs saturated; WSD, k64, NCL, aux and pairwise losses dead at ensemble size).
  - DCN / TabR / PairTower: all ~0.004 below.
- Recipe (reproduce_mini.py):
  - tabm-mini, k 32, 3 blocks, width 256, dropout .25, wd .03, AdamW lr 1e-3 x 0.8^(epoch-3), batch 1024.
  - PLE 32 bins x d8, log normalisation.
  - Features: top-250 by XGB gain, plus the low-cardinality categoricals.
  - Epochs: best valid epoch, reused for the full refit.

**Theory -> levers, in order (one path, taken deep; screen each at 2 paired seeds on V2, keep on solo V2):**
1. **Input selection, for stability as well as gain.** This is the biggest NN lever measured: top-250 beat the rich block by
   +0.0005 on Arsen's split. It works by cutting noisy and drifting inputs. Test is 40 h out, so stability should pay more there than on V2.
   - Sweep k in {150, 250, 400}.
   - Gain source: Arsen's XGB vs our stable-core XGB (drift-robust, best XGB 0.84124).
   - Optionally drop the drift-screen blocks.
2. **Absolute timestamps out, relative ages in.**
   - The rich block feeds raw feature57-59 (epoch creation times) next to their ages.
   - Test creation times sit beyond the train range, mostly for the novel items.
   - PLE does not clip its edge bins, so the NN extrapolates linearly on them. That is harmless at 0-13 h and unknown at 40-78 h.
   - Arm: drop feature57-59 (keep age_*_days, hour, sin/cos). V2 may show ~0 or a small loss: the XGB timestamp drop cost -0.0002 at 0-14 h.
   - This is a horizon bet, so read it on novel-item rows and on the late V2 hours too.
3. **Cold-start augmentation ("history dropout").**
   - What: for 10-20% of training rows per batch, replace the item / author history and counter inputs with new-item values (NaN token).
   - Why: the model learns the content-embedding fallback it needs for the 16% (late: 23%) of test rows with unseen items.
   - Measured edge: the NN advantage is 3x larger on novel items. Secondary read: V2 novel-item AUC (11% of V2).
4. **Recency.**
   - After normal training, fine-tune 1 epoch on the last 24 h of the fit window at lr/10.
   - Or: sample weights exp(-age/48 h).
   - Why: test follows the last train day. The earlier hl24 drift proxy gave +0.00056 (unverified).
5. **Seeds last.**
   - Seed bags follow s_M = s_inf - g/M: from 3 seeds (0.84129), g ~ 0.00024, so 10 seeds ~ +0.00006 solo.
   - Sure but small: spend it on the final recipe only.

**Reads for every arm** (keep decisions on solo V2, the hive's only CV):
- solo V2 at 2 seeds (2-seed noise sd ~0.00013);
- V2 novel-item AUC;
- late-V2 (8-13 h) AUC and time slope (work/blendlab/nn_time.py);
- equal-mean delta in the 24-leg pool.
A gap fold (fit to ~Oct 27 06:00, valid 24-36 h later) would test the 40 h horizon directly. It needs Siddhant's OK (V2-only CV rule).

**Honest size:** each lever is 0 to +0.0003 solo, and the blend gain is about a third of that. Any new NN needs a full refit to enter a final file.
