# NN2 "PairTower": a second, structurally different NN to blend with champion c5

_Claude Code, 2026-11-24 03:35 IST. Research: local CTR library (DLRM, DCN-v2, GDCN, FinalMLP, Wukong, CL4CTR, embedding-collapse) plus web (AT4CTR, IntTower, DirectAU, DCNv3, CETNet). [S] marks a sourced claim; [I] marks our inference. Nothing is run yet._

> **Result (2026-11-24 13:45, LOG):** ran on V2 (W12). Solo 0.83643 (−0.0039 vs c5(2)), corr 0.973 with c5, InfoNCE +0.0000 at the peak; c5(2)+PT(2) best 0.84001 < c5(4) 0.84076 at every arm and epoch. **Closed, not adopted.**

**Goal.** A second NN whose predictions differ from c5's but are nearly as good, so that **c5 + NN2 beats c5 with the same number of extra seeds**. The bar is not "c5 2 seeds" (0.84044 on V2) but **c5 at 4 seeds (0.84076 on V2)**: adding any 2 models adds seed averaging too.

## Why a two-tower design
- The data's strongest signal is the user×video geometry of ShareChat's own pretrained vectors (f26-32 user, f40-46 video, f33-39 / f47-53 biases). For example, dot(f30, f46) + biases alone scores 0.779 AUC. These are outputs of production two-tower / matrix-factorisation models.
- c5 sees them only as projected inputs plus 147 hand-made dot / cos / latent features, fed into an MLP. An MLP approximates dot products poorly; a tuned dot product beats learned MLP similarity (Rendle et al., RecSys 2020 [S]).
- A model whose logit is built from explicit user×video products should therefore err differently [I].
- Not overlapping other paths: the transformer path owns tokenized attention + augmentation-contrastive (SimCLR views). Here there are no tokens and no views. The contrast is user-vs-video (retrieval), not view-vs-view.

## Architecture (≈1.3M params)

| Part | Inputs | Encoding | Differs from c5 by |
|---|---|---|---|
| User tower | f26-32 (7×32), f33-39, null flags | LayerNorm → MLP 256-256 (SiLU) → 8 heads × 32 | c5 mixes everything in one MLP |
| Video tower | f40-46 (7×32), f47-53, null flags | same, separate weights | — |
| Pair layer | both towers + raw vectors | FvFM over all 49 raw pairs: s_ij = Σ_k u_ik·r_ijk·v_jk. r is init 1 on the known true pairs (30,46), (32,43), (31,44), 0.1 elsewhere. Plus 64 head-dot products m_u^a·m_v^b/√32 (DLRM interaction [S]) | c5 gets fixed hand-made dots |
| Context stream | all other numerics (no hand-made crosses), 16 categoricals | rank-Gauss: Φ⁻¹ of the fit-window empirical CDF, NaN → 0 + mask; block 313-622 through a 310→32 linear bottleneck; categoricals 8-d; MLP 3×512 → c | c5 uses PLE bins |
| Logit | | b + w·c + Σ_p 2σ(g_p(c))·w_p·s_p + linear on the 14 bias scalars (context-gated pair scores; the gate is FinalMLP Eq. 4 [S]) | |

Context features are kept **out** of both towers on purpose. Otherwise the contrastive loss can be solved by matching shared context, a shortcut [I].

## Auxiliary loss: in-batch user↔video InfoNCE with popularity correction
- L_ui = −(1/n₊) Σ_{i: y=1} log[ exp(z_ui·z_vi/τ − log p_i) / Σ_{j∈B} exp(z_ui·z_vj/τ − log p_j) ], and L_UIM = L_ui + L_iu (AT4CTR §3.3 Eq. 6-7 [S]; IntTower Eq. 10 [S]).
- z = L2-normalised tower heads, τ = 0.07 (AT4CTR §4.4 [S]).
- **logQ correction** (Yi et al., RecSys 2019 [S]): p_j = frequency of the item (feature18) in the fold's fit rows.
- **False-negative mask:** negatives j with the same item as i are dropped [I]. One author holds 45% of rows.
- **Total:** BCE + λ·L_UIM / (2 ln B). λ is screened at {0, 0.1, 0.3}; λ = 0 is the architecture-only control.
- **Compliance:** batches are random fit rows, never grouped by request. In-batch negatives and feature18 are used only in the training loss. Inference is row-local, the same argument as the transformer path's InfoNCE.
- **Source evidence:** UIM aux +0.0012 / +0.0020 AUC (AT4CTR Table 3 [S]). IntTower 0.8974 vs DCN 0.8964 vs a plain two-tower 0.8697 (Table 2 [S]).

## Expected outcome [I]
- Standalone: c5 −0.001 to −0.004.
- Logit correlation with c5: 0.93-0.96, against 0.99 for c5 seed vs seed.
- Blend: +0.0004 to +0.0012 over c5 at equal model count.
- Stop if V2 standalone < c5 −0.004, or if c5(2) + NN2(2) ≤ c5(4) = 0.84076.

## Test protocol (same rules as the rest of the path)
1. **Save champion weights:** c5 seeds [0,1] on V2 with save_model (bit-identical rerun, ≈3 min). The weights reload and reproduce the predictions (CPU-verified 03:25).
2. **NN2 screen on V2,** seeds [0,1], per-epoch preds. Arms λ ∈ {0, 0.1, 0.3}, run one after another in one task. Report standalone AUC, logit correlation with c5, and the blend vs c5 at 4 seeds (equal-weight logit average; the weight is chosen on another fold, never on V2 itself).
3. **Winner on K1/V1/K3** only if step 2 passes. Then NN2 becomes a second deliverable next to c5.
4. Each task: live log analysis → results / EDA → LOG + LESSONS → dream pass → next task.

## Cost
- Measured TabM: 15 s/epoch on H100. PairTower is about 10x less compute [I]: est. ≤10 s/epoch, ~2.5 GB of data on the GPU.
- Step 1: ≈$0.25. Step 2 (3 arms × 2 seeds × ≤10 epochs on V2): ≈$1-1.5. Step 3: ≈$2.
- Build + CPU tests: about 1-1.5 h of local work, no GPU.

## Ruled out (with reasons)
- **Wukong-ME (stacked FM + 2 embedding sets + Tri-BCE):** #2 in the research. It tokenises the 14 vectors (overlaps the transformer path), and Tri-BCE pushes members to agree (our seed-diversity lesson).
- **GDCN-P + DirectAU:** #3. It shares c5's flat input, so it is the least diverse.
- **Pairwise / listwise / supervised-contrastive add-ons:** measured or sourced at ≤ +0.0002.
- **CL4CTR:** masked-view contrast is the transformer's family; its alignment and uniformity terms target rare IDs, which we don't have.
- **KL mutual learning or distillation from c5 / XGB:** these raise correlation, which defeats the purpose.
