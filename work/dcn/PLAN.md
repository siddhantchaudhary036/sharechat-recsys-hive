# DCN path: plan to make the DCN a real leg

_Claude Code, 2026-11-24 21:45 IST. Plan only: nothing has run. Revises Claude's 20:30 draft (kept in section 9)._

## The ask (Siddhant)

- **GO / NO-GO on GPU for this path only** (NN GPU is parked since your 14:25 note).
- Spend: **~$3 to the G2 verdict, ~$5-6 all-in.** Modal `modal-acct-k`, H100, one task at a time,
  each task priced in chat before launch.
- Last training launch Wed 09:30 IST; leg cut-off Wed 12:00.
- Odds, honestly: **~1 in 4** that the cross block beats c5 on 4 folds (literature: 0 to +0.0005 vs a TabM
  backbone); **~1 in 10** that it moves the blend by ≥ +0.0001 (see 1.4). It stops after ~$0.7 if the first
  two screens are flat.

## 1. Where the DCN stands (verified)

| Run | Setting | Result |
|---|---|---|
| dcnv2 sandbox (Muse it1-it20) | 60k / 150k rows, CPU | deep-only won; cross branch ≈ 0; 150k 0.8257 |
| blend (Muse it6) | merge contract, epoch 5, 2 seeds | 0.83511; Caruana transfer +0.00028, not adopted |
| merge-2 dcn2 (#119) | merge contract, quantile inputs, epoch 5 | **0.83572**; 7-leg Caruana H1 +0.00009 / H2 -0.00013; weight 3-6% |
| TabM c5 (reference) | merge contract, fixed E4, M=2 | **0.83949** 4-fold; V2 0.84034 (M=2), 0.84076 (M=4) |

### 1.1 What is wrong with the current DCN (checked in code)

1. **It is not a DCN.** `DCN_CFG` in `work/merge/legs2_core.py:219` is `mode="deep-only"`: a 2x128 MLP.
2. **Sized at 60k rows** where seed noise is ±0.004. Most it2-it20 verdicts (hidden 128 > 256 > 512, rank 16)
   sit inside that band.
3. **Cross tested only on raw scalars** (724 z-scores), never on field embeddings, never at full scale.
4. **Weak inputs.** One quantile score per feature. c5 has PLE (32 bins x 8 dims), 16 cat embeddings
   (d 8), the 14 raw-embedding projections (d 16) and missing/null flags.
5. **Weak recipe.** Adam, no wd, batch 1024, 6-epoch cosine. c5: AdamW wd 1e-2, batch 2048, warmup 300,
   3x512, dropout 0.15, k=32 BatchEnsemble, adapter init `normal_chunk`.

### 1.2 The change from the 20:30 draft: build the DCN on c5, not next to it

The draft's Phase 1 chassis (TabM recipe + PLE + cat embeddings on a deep-only MLP) is `nn_modal.py`
with `k=1`. It would rebuild c5 minus its ensemble, and land below c5. The hive's own lesson (LESSONS,
nn-pipeline step 8): a new head on the same rows lands ~0.004 below TabM at corr 0.97 and earns ~0 blend
weight. Siddhant's rule: never trade strength for decorrelation.

So **the strongest DCN we can build is c5's BatchEnsemble tower as the deep branch plus a cross network
over c5's token vector.** Call it **DCN-T**. It is a real DCN-v2 (cross over field embeddings + deep tower),
and it either beats c5 or it does not. No 60k-row sizing, no new chassis, no third NN leg at 0.004 below.

Consequences:
- **Code:** fork `work/nn-pipeline/nn_modal.py` into `work/dcn/dcn_modal.py` (the nn-pipeline folder is not
  edited). Add cross knobs only. `cross_layers=0` must reproduce c5 bit-identically (CPU test).
- **Free paired reference:** c5 seeds 0,1 at fixed E4, per-epoch preds, already on `tf-sharechat` for all 4
  folds. Cross modules are created **last** and zero-initialised, so init RNG and batch order match c5
  exactly; the only difference in a screen is the cross block.
- **Noise band known:** paired c5-vs-variant noise on V2 at M=2 is about ±0.00012 (LOG #75).

### 1.3 Priors that lower the odds

- A learned low-rank bilinear user x video interaction on c5's inputs lost -0.00048 (`b32_bil16`, W3).
- sid XGB: a learned rank-r interaction lost to the fixed dots; it only works as a residual on top.
  DCN-T follows that: zero-init residual cross, the 49 engineered crosses stay as inputs.
- TabReD (time-split industrial, closest to us): DCNv2 is no better than an MLP.

### 1.4 Blend arithmetic (why the bar is high)

c5 M=2 -> M=4 gave +0.00041 solo but only **+0.00002** in the V2 Caruana (#119). Linear blending tops out
around 0.8405. If DCN-T replaces c5 as the NN leg, a solo gain of ~+0.0005 may be worth ~+0.0001 in the
blend. A gain that small is real but will not move the public score much. That is why the gates read the
blend at every step, not only at the end.

## 2. What the literature says

Read from the papers in `research/sources/06-nn-methods/` (line numbers approximate).

**Dense, ID-free tables (our setting): a cross alone is worth ~0 or less.**
- TabReD (Table 3): MLP 0.8545, DCNv2 **0.8466**, MLP-PLR 0.8568 on HomeCredit. Average rank: DCNv2 7.6, MLP 5.0.
  The paper's verdict: DCNv2 is "no better than the MLP baseline".
- TabM paper (Fig. 8): DCN2 ranks **last of 22** models. HomeCredit AUC (Table 20): DCN2 .8471, MLP† (PLE) .8568,
  TabM .8599, TabM†mini .8635.
- **The 0.004 gap between our DCN and TabM is exactly the PLE + BatchEnsemble effect.** TabM vs MLP with the same
  embeddings: +0.003 to +0.007 on HomeCredit. That gap is recovered by the backbone, not by a cross.
  This is why DCN-T uses c5 as its deep branch.

**CTR (ID-heavy) data: the cross wins are real but small, and shrink under tuning.**
- DCN-v2 paper: Criteo DNN .8098 -> DCN-V2 .8115 (+0.0017). Crosses x0 = concat(embeddings, dense).
  Stacked is better on Criteo, parallel on ML-1M. Gains flatten above rank 64 (~#features) and beyond 2 layers.
  Mixture-of-experts (DCN-Mix) made no difference.
- BARS (tuned): Criteo DNN 81.40, DCNv2 81.45. Spread across all models < 0.1%.
- GDCN: Criteo DNN .8139, DCN-V2 .8144, **GDCN-P .8161** (+0.0017); Avazu +0.0011. Gated cross keeps improving to
  4-8 layers where ungated degrades after 2-4. Setup: 3 gated layers, DNN 400x3, dropout 0.5, batch 4096.
- FCN / DCNv3 (arXiv 2407.13349, KDD'26): Tri-BCE `L + w_x L_x + w_d L_d`, `w = max(0, L_branch - L)`.
  Removing it costs 0.0007-0.0018 AUC. Criteo DNN 81.40 -> FCN 81.63.
- On content-embedding video sets (Wukong's MicroVideo / KuaiVideo), DCNv2 trails MaskNet and FinalMLP.

**Calibration for DCN-T:** expected solo effect vs c5 is **0 to +0.0005**. Best bet: GDCN-gated cross, 2-3 layers,
rank ~64 on PLE embeddings, with Tri-BCE so the cross branch cannot idle. Below +0.0001 about half the time.
The one dense-data paper found (arXiv 2507.23267, financial transactions) reports DCNv2+PLR above plain MLP,
mostly from the PLR part.

**Alternative in the same family, not planned:** FinalMLP two-stream bilinear fusion (+0.0012 over MLP on Criteo,
bilinear fusion > gating in its ablation). It is a different interaction mechanism; it gets its own path only if
DCN-T shows a pulse.

## 3. Model: DCN-T

```
x0 = concat(PLE(num) [nf x 8], miss flags, emb projections [14 x 16], embnull, cat embs [16 x 8])   # c5's h0, din ~6.5k
cross:  x_{l+1} = x0 * (U_l (V_l x_l) + b_l) [* sigmoid(G_l x_l) if gated] + x_l      # low-rank, U_l zero-init
deep:   c5's BatchEnsemble 3x512, k=32 (unchanged)
```

Two placements, both start exactly at c5:
- **stacked** (`cross_mode="stacked"`): the deep tower reads x_L instead of x0. The cross is a learned
  multiplicative residual on c5's tokens; with U=0, x_L = x0.
- **parallel** (`cross_mode="parallel"`): x_L - x0 -> Linear(din, 64, zero-init) -> added to each member's last
  hidden before the head. The cross output is shared by all k members (computed once per row: cheap).

Cost: the cross is ~2 x din x rank FLOPs per row per layer; the first BatchEnsemble layer is din x 512 x k.
The cross adds < 1% compute; screens cost the same as a c5 run (~15 s/epoch on V2).

Optional knobs (one per screen, only if the base cross shows a pulse):
- `cross_gate`: GDCN gate.
- `tri_bce`: DCNv3 Tri-BCE aux heads on the cross-only and deep-only outputs (parallel mode only).
- `cross_rank` 64 -> 128, `cross_layers` 2 -> 3.

## 4. Gates (decided before any run)

Adoption rule inside the path: one change per step, kept if mean Δ ≥ +0.0001 and ≥ 3/4 folds up
(Siddhant 23 Nov; screens on V2 must clear +0.00012, the measured paired noise). Every verdict is the 2-seed
logit bag at **fixed E4**. Per-epoch preds are diagnostics only.

| Gate | Test | Pass | If it fails |
|---|---|---|---|
| **G0 code** | CPU: `cross_layers=0` == c5 bit-identical; resume test; loss falls with cross on | exact match | fix before any GPU |
| **G1 pulse** | X1 (stacked) and X2 (parallel) on V2 vs c5 seeds 0,1 | best arm ≥ **+0.00012** on V2 | **close the path** (~$0.7 spent) |
| **G2 4-fold** | best arm (after up to 3 knob screens) on K1/V1/K3/V2 | mean ≥ +0.0001, ≥ 3/4 folds | close; log as dead |
| **G3 blend** | Caruana base4 with DCN-T in place of nn, honest H1/H2 | H1 **and** H2 ≥ base4 | DCN-T stays a measured result, c5 stays the leg |
| **G4 deliver** | full fit at c5's step count, M=8 seeds, weights saved | Siddhant's OK | — |

## 5. Steps

### Phase 0: build (CPU, ~1.5 h, $0)

- **0.1** Copy `nn_modal.py` -> `dcn_modal.py`, `configs.py` -> `dcn_configs.py`, `launch.py` -> `dcn_launch.py`.
  Own Modal app name (`dcn-t`), own results dir on `tf-sharechat` (`/vol/dcn/`), reads the nn caches read-only.
- **0.2** Add `cross_layers, cross_rank, cross_mode, cross_gate, tri_bce` (all off by default). Cross modules
  created after every existing module (the PLAN 2.12 convention).
- **0.3** CPU tests (adapt `test_aux_cpu.py`): c5 bit-identity with the cross off; cross on: loss falls, a killed
  seed resumes bit-identically, pred lengths right, x_L == x0 at init.

### Phase 1: pulse (V2 only) -> G1

| # | Arm (vs c5 seeds 0,1, fixed E4) | Why |
|---|---|---|
| X1 | stacked, 2 layers, rank 64 | DCN-v2 as published (cross then deep), on field embeddings |
| X2 | parallel, 2 layers, rank 64, projected 64 into the head | DCN-v2 parallel; keeps c5's tower input untouched |

One task, both arms, ~10 min H100, **~$0.7**. Read: solo Δ per seed, Δ per epoch, time sextiles, Pearson vs c5,
V2 Caruana with base4 (CPU, free).

### Phase 2: knobs on the G1 winner (V2), then 4 folds -> G2

| # | One change | Why |
|---|---|---|
| X3 | + GDCN gate | GDCN-P +0.0017 over DCN-V2 on Criteo; gate filters noisy crosses |
| X4 | + Tri-BCE (parallel only) or rank 128 (stacked) | Tri-BCE removal costs 0.0007-0.0018 in FCN / more capacity |
| X5 | 3 layers | only if X3 helped (gating is what makes depth safe in GDCN) |

Each ~$0.35 on V2. Then the champion arm on K1/V1/K3 (V2 already done), **~$1**.

### Phase 3: make it a leg -> G3 / G4

- **S1** seeds 2,3 on 4 folds (~$1), M=4 against c5 M=4 (V2 already has c5_s23).
- **M1** Caruana: base4 with DCN-T in place of nn; base4 + DCN-T as a 5th leg (diagnostic). CPU, free.
- **F1** only if G3 passes: full fit at c5_full's length (stop_steps 2583), M=8, weights saved. ~$1. Needs your OK.

## 6. Timeline (IST)

| Window | Work | Cost |
|---|---|---|
| Tue 21:45-23:15 | Phase 0 (CPU) | $0 |
| 23:15-00:00 | X1 + X2 -> **G1** | ~$0.7 |
| 00:00-02:30 | X3-X5 (one task each, LOG + dream note between) | ~$1 |
| 02:30-03:30 | 4-fold -> **G2** | ~$1 |
| 03:30-05:30 | seeds 2,3 + Caruana -> **G3** | ~$1 |
| Wed by 09:30 | full fit, only with your OK | ~$1 |

## 7. Not doing (measured dead)

- A standalone deep-only / k=1 DCN leg: lands below c5 at corr ~0.97 (LESSONS step 8; dcn2 weight 3-6%).
- More seeds or tuning of the 2x128 dcn2; re-tuning lr / dropout / batch.
- Dropping the engineered crosses (-0.0154 sandbox, -0.0063 contract solo).
- Raw-embedding bilinear (`b32_bil16`, -0.00048).
- Oracle-epoch numbers in any verdict.

## 8. Bookkeeping on claim

PATHS.md row `dcn`; board post; STATUS line. Code in `work/dcn/` only. Every GPU task: `modal container list`
on the profile first, priced in chat, detached, checkpointed per epoch (the nn_modal resume path).

## 9. What changed vs Claude's 20:30 draft

- Phase 1 chassis dropped: it is `nn_modal.py` with k=1, and a standalone head 0.004 below c5 earns ~0.
- The draft's Track B (cross inside c5) becomes the main line; its G1 "≥ 0.8385 chassis" gate is replaced by a
  paired pulse test against c5's saved preds (free reference, known ±0.00012 noise).
- Fork `nn_modal.py`, not `legs2_core.py`: c5's inputs, recipe, resume and full-fit code come for free.
- Timeline shifted to start at 21:45; total ~$5 instead of ~$6.
