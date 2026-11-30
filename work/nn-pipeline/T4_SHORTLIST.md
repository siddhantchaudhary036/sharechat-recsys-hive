# NN improvement shortlist for Kaggle T4 (proposed; no GPU spent yet)

_Claude Code, 2026-11-23 21:40 IST. Base = `c4` (TabM k32, PLE 32 bins), 4-fold mean **0.83936**._
_Sources: research/solutions-playbook.md §3, work/nn-pipeline/PLAN.md, research/sources/06-nn-methods._

**Constraints.**
- Kaggle T4 only, 1 GPU job at a time, ~30 GPU-h/week, deadline Wed 25 Nov 23:59 IST.
- Measured: c4 takes 14.3 H100-min per config.
- Estimated, not measured: T4 is ~8–12× slower, so ~2 h per config as the code stands.
- So each run must be cheap and high-prior.

## Measured today on CPU (0 GPU)

1. **Config bags lose to seed bags; do not spend T4 on them.**
   - Logit-mean bags of existing OOFs vs c4 (2 seeds), 4-fold mean Δ:
     - c4+c4_reg (4 runs): +0.00030, better on 4/4 folds;
     - 6-config bag (12 runs): +0.00024;
     - 10-config bag (20 runs): +0.00025.
   - More seeds of c4 alone are expected to give +0.00035 at 4 runs and +0.0005 at 8 (the measured 1/M seed curve, PLAN §2.5).
   - Prediction correlation between configs is 0.995–0.999, so they carry no real diversity.
   - Final model: 6–8 seeds of one best config.
2. **The V2 fold alone predicts the 4-fold verdict.**
   - Across the 15 W3/W4 arms, V2 alone agreed in sign with the 4-fold mean Δ for 14/15 arms (corr 0.83); K3+V2 for 15/15 (corr 0.92); K1 alone 12/15 (corr 0.79).
   - Protocol: screen on V2 (32% of a config's cost). Kill if Δ ≤ 0; otherwise run K1/V1/K3 and apply the keep rule.

## Efficiency first: makes the T4 affordable

| # | Change | Why | Expected effect |
|---|---|---|---|
| E1 | **Shared first layer**: the 6.7k→512 projection is computed once per row, not 32 times; members split from layer 2 (random-sign adapter moves there) | Layer 1 is ~85% of FLOPs, and its `x*r` tensor is (2048, 32, 6731) | ~5–6× fewer FLOPs per step. AUC −0.0002..0: a guess, since members lose input-level diversity. Adopt as the T4 base if ≥ −0.0001 |
| E2 | **Fixed step budget + linear cooldown (WSD)**, no early stopping | Today each seed runs best+2 ≈ 6–8 epochs; a 3-epoch budget halves the work | ~2× cheaper, and PLAN's #1 AUC idea (below) |
| E3 | **Data prep in a CPU-only Kaggle kernel**, saved as a dataset; GPU kernels only train | Prep is ~1 min per fold on an H100 today; on Kaggle it would burn GPU quota | Saves quota; prep runs once per encoding change |
| E4 | fp16 autocast + GradScaler (T4 has no bf16); features stored fp16 on the 16 GB GPU | Required for the port | Must reproduce c4 within ±0.0001 on V2 before any arm counts |

## AUC ideas, ranked: one change each vs the T4 base, V2 screen first

| # | Idea | Kind | Expected Δ | Evidence |
|---|---|---|---|---|
| 1 | **WSD cooldown at a fixed 2.5 / 3 / 3.5-epoch budget** | near-deterministic | +0.0002..+0.0006 | Every peak comes at lr 0.64–0.8e-3, so the model is never annealed. A lower flat lr hurt (−0.00012). It also fixes the FULL refit length (PLAN §2.6–2.7) |
| 2 | **Learned NaN state in PLE** | encoding fix | 0..+0.0003 | 240 of 245 NaN columns encode NaN as "below the first edge"; only 5 get a flag (PLAN §2.11) |
| 3 | **Tie-aware PLE edges**: re-spend the 23% zero-width bins on the 175 zero-inflated counters | encoding fix | +0.0001..+0.0004 | bins16→32 was the largest model-side win (+0.00054), so resolution matters here |
| 4 | **Target-aware (tree) PLE edges**, fit on fit rows only | encoding | ±0.0003 | Arsen's compliant 0.835 TabM uses them; PLR paper |
| 5 | **N(0,1) adapter init** per (member, feature) | init | +0.0001..+0.0004 | TabM's default; c4's 2-seed gain did not grow with k, so member diversity is capped |
| 6 | **Independent batches per member** | diversity | +0.0002..+0.0006 | Same diversity-cap evidence. **Conflicts with E1** (members see different rows), so test only if E1 is rejected |
| 7 | **PLE version B**: linear path plus zero-init piecewise part, no ReLU | encoding | 0..+0.0006 | rtdl recommends it at d ≤ 12; we run ReLU at d=8 |
| 8 | **Third counter-rate group f155..166/(f154+1)** (12 features; sid's `rates` block has it, the NN only has f61–72/f60 and f74–85/f73) | feature | 0..+0.0001 | Inputs are saturated, so expect little. It is still the one item in sid's block list the NN lacks, and it costs only a V2 screen |

**Not worth T4 time** (measured dead):
- new input features: the residual probe and W4 give ≤ +0.0001 (inputs are saturated);
- ID tables, pairwise/AUC loss, corruption alone, bilinear heads, wider nets, flat lower lr, config bags.

## Auxiliary losses from Siddhant's CIBMTR-HCT 11th-place NN (W5 arms; code ready, CPU-tested)

The notebook's NN (`research/final-11th-place-submission.ipynb`, cell 2) uses three loss pieces, each mapped onto our AUC task as a knob in `nn_modal._loss`:
1. **Main loss = margin hinge over every pair in the batch** (C-index aligned). Our AUC is exactly the share of correctly ordered (pos, neg) pairs.
2. **A small aux head** (hidden → hidden/3 → GELU → 1) on the last hidden state, with MSE to a second target at weight 0.27.
3. **0.1 × the std of per-race losses**, matching the race-stratified metric.

It also uses cosine annealing + SWA; shortlist arm 1 (WSD cooldown) and PLAN A0 (EMA/snapshots) already cover those.

| Config | Knobs | HCT piece | Prior on our data |
|---|---|---|---|
| `c4_hct` | bce_w 0.27, pair_w 1.0 hinge, margin 0.26 | 1 (ranking main + pointwise anchor) | −0.0003..+0.0002. Our pair03 (BCE + 0.3 softplus, 8 sampled negatives) lost −0.00025 on 4/4 folds; this is the untested reverse weighting, in hinge form, over all pairs |
| `c4_pairh10` | pair_w 0.1 hinge | 1, as a small add-on | ±0.0001 |
| `c4_auxhead` | aux_head 0.27, MSE | 2 | ~0 ± 0.0001: we have no second target, so this is deep supervision on the same label |
| `c4_grp` | grp_std 0.1, 6 time bands of the fit window | 3, with time bands as the groups | ~0 on CV; insurance against within-train drift |
| `c4_ncl` | ncl 1.0 (negative-correlation learning) | not HCT; targets the measured member-diversity cap (PLAN §2.5) | ±0.0002, speculative |
| `c4_hctfull` | 1 + 2 + 3 together | the whole recipe | only if 1–3 are each ≥ 0 |

**What does not carry over:**
- HCT's aux head learned from a *different* target (event time). This dataset has one label and identical train/test columns.
- The only label-like second targets are request-context quantities, which CONTEXT.md bans under the row-independence note.
- The race-std term is metric-specific; our metric is a single global AUC.

**CPU test** (`test_aux_cpu.py`, small model on synthetic data):
- All knobs at default reproduce the W1–W4 BCE bit-exactly.
- The aux head leaves the main init bit-identical, so runs stay paired.
- Every arm gives a finite loss and gradients; the time bands map correctly.
- On 20k synthetic rows the pairwise arms learned much faster (AUC 0.80 vs 0.55 for BCE after 3 epochs). That is an early-training/small-data effect and says nothing about 1.5M real rows.

**Plan:** V2 screen `c4_hct` first. It is the notebook's core idea and the only arm with a real chance of a large move either way. `c4_ncl` comes next.

## Suggested order and rough budget (estimates until the first T4 run is timed)

1. Port + c4 on V2 at fp16 (check). Then E1 on V2.
2. Arm 1 (WSD, 3 budgets) on the adopted base: V2 screen, then 4 folds for the winner.
3. Arms 2–5 as V2 screens; survivors go to 4 folds; stack the keepers once.
4. Final: 6–8 seeds of the stacked config on FULL at the WSD budget.

- If E1+E2 land, this fits in ~12–18 T4-hours.
- If E1 fails, drop arms 4–7 and keep 1–3 plus the final.
