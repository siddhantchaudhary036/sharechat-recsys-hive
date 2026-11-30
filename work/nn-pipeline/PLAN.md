# TabM NN improvement plan: synthesis of 5 research reports plus the W1–W3 results

**Base model.** `c4` = v0 + `n_bins=32` + `k=32`. It is the W3 champion, with a 4-fold mean of **0.83936** (K1 0.83819, V1 0.83858, K3 0.84022, V2 0.84047). V2 now exists for every config, so the brief's "V2 lost" no longer holds; the v0 4-fold mean is 0.83848.

**One change vs c4, not vs v0.** The brief asks for one change vs v0. The hive's verified champion has already absorbed two kept changes on top of v0, so every arm below is **one change vs c4**. Each runs on 4 folds × seeds [0,1] under the unchanged keep rule: mean paired Δ ≥ +0.0003 and at least 3 of 4 folds better.

**W2/W3 overrides the reports.** W2/W3 (`work/nn-pipeline/results/W2_summary.md`, `W3_summary.md`) already tested 10 of the reports' ideas: k32, bins32, ema, pair, corrupt, ids, bilinear, top flag, w768 and lr5e-4. Those measured verdicts override the reports' priors.

**W4 is still running.** It is the input-side wave: c4_eng2, c4_sidte, c4_sidemb, c4_sidgrp, c4_sidnum, c4_reg.

**Code references** point to `work/nn-pipeline/nn_modal.py` @ 7459445.

---

## 1. TL;DR: the 5 experiments most likely to move the fold-mean AUC

| # | Experiment | Wave | Expected Δ vs c4 | Why it ranks here |
|---|---|---|---|---|
| 1 | **Fixed-budget WSD schedule**: warmup, then constant LR, then a linear cooldown to 0.02×lr, with no early stopping; budgets 2.5 / 3.0 / 3.5 epochs | A | +0.0002..+0.0006 vs c4 at a pre-registered epoch | The peak always comes while lr is still 0.64–0.8e-3, and the model is never annealed. A uniformly lower lr hurt (lr5e-4 −0.00012), so the signal is "anneal", not "lower". It also turns the FULL-refit length into a validated number. |
| 2 | **Independent per-member batches** (TabM's default; c4 feeds one batch to all 32 members) | B | +0.0002..+0.0006 at 2 seeds | Doubling k left the 2-seed gain unchanged (+0.00076 at k16, +0.00074 at k32). Something shared caps member diversity, and batch order is the cheapest shared thing to separate. |
| 3 | **PLE version B**: a linear path plus a zero-init piecewise part, no ReLU | B | 0..+0.0006 | PLE resolution was the largest model-side win (bins32 +0.00054). d_ple 16 was neutral, so this tests the parametrisation, not the width. |
| 4 | **N(0,1) first-adapter scale per (member, feature)** (the TabM† init; c4 uses ±1 per input dimension) | A | +0.0001..+0.0004 | About 8 lines, and the init stays exactly paired. It targets the same diversity cap as #2. |
| 5 | **Tie-aware PLE edges**: at 32 bins, 4,223 of 18,688 bins have zero width because they sit on mode values; re-spend them | A | +0.0001..+0.0004 | A change to `_prepare` only. 175 columns are zero-inflated, mostly the counters. |

- **Free with A0** (an instrumented re-run of c4 that does not change its training trajectory): verdicts on bias-corrected EMA, snapshot averaging and a fixed-epoch reference, all scored offline. W3's EMA loss was a confound; see §2.8.
- **Do regardless** (no keep-rule test needed):
  - Final model = 6–8 FULL seeds (+0.0003..+0.0005 over 2 seeds, from the measured 1/M curve).
  - Use a step-budgeted refit. The DEFAULT `final_epochs=4` probably overshoots on 1.54M rows (§2.7).
- **Realistic ceiling.** Keepers stack to about +0.0005..+0.0012 CV over c4, i.e. 0.8399–0.8405; extra seeds add on top of that.
- **Polish-regime warning.** 7 of 9 W3 arms landed within ±0.00012, so model-side tuning is in a polish regime. The big architecture bet is the separate `work/transformer` claim.

---

## 2. Error-analysis findings and what they imply

| # | Finding | Numbers | Implication |
|---|---|---|---|
| 2.1 | The NN beats an equal-feature XGB, and the NN+XGB blend gain is shrinking | c4 vs sid's champion 8d31351f (base+emb_cross, raw dims dropped): +0.00140 / +0.00138 / +0.00098 / +0.00105 (mean +0.0012). vs XGB base: +0.0076. Blend with XGB base at w_NN 0.8: +0.00025 for c4, against +0.0005 for v0 | The NN has absorbed most of the complementary signal. A distillation-from-XGB ceiling is now ≤ +0.00025. |
| 2.2 | The NN wins every segment but one | Author bands +0.003..+0.013; unseen items, unseen users, every 3h band and every sixth of the valid window +0.005..+0.011. The exception is rows with a null user embedding (0.7% of rows): −0.006..−0.011, with a global stake of ≤ 0.00001 | Nothing segment-specific is worth fixing. |
| 2.3 | No headroom between the two regimes | AUC within the top author 0.876 vs the rest 0.806–0.809; base rates 3.5% vs 5.9%. 48% of pos–neg pairs cross regimes. The best logit offset on top-author rows is 0 in 8 of 9 (fold, half) splits. isTop stacker −0.00005..+0.00001. W3 top_flag +0.00003. W2 pair03 −0.00025 (worse on 4/4) | Regime inputs, regime heads and pairwise aux losses have nothing left to fix. The weak spot is ranking inside the rest regime, and only generic gains reach it. |
| 2.4 | The inputs are saturated | Residual probe: LightGBM on [logit(NN), candidate], split by half-window. Its positive control (XGB OOF) adds +0.00023..+0.00037. Every train-fit, row-local candidate comes out ≤ +0.0001: author/item/f20/user TE + counts −0.00075..+0.00011; embedding-cluster TE −0.0005..−0.0002; Hadamard/bilinear −0.00105..−0.00005; PCA of 313–622 −0.0007; lag pairs −0.00093; rational denominators ≈ −0.001. W3 bil16 −0.00048 (4/4); W2 ids −0.00003 | W4 is predicted to be null, except perhaps c4_reg. Do no input work after W4. |
| 2.5 | Variance is the largest remaining lever | 2-seed average over the mean single seed: v0 +0.00083 / +0.00078 / +0.00064 (K1/V1/K3); b32 (k16) +0.00084 / +0.00079 / +0.00058 / +0.00082; c4 (k32) +0.00071 / +0.00066 / +0.00065 / +0.00095. Seeds differ by only 0.0001–0.0003 AUC | k does not capture this gain, so something shared (batches, adapter init) needs separating (arms A2, B1). The final model needs 6–8 seeds. The 1/M model gives +0.00035 at 4 seeds and +0.0005 at 8. |
| 2.6 | Mild dense overfit plus endpoint noise | c4 best epochs: K1 4,4; V1 4,4; K3 3,4; V2 6,3, all at lr 0.64–0.8e-3. AUC drops 0.0008–0.0019 within 2 epochs of the peak while train loss keeps falling (0.1602 → 0.1577). lr 5e-4 throughout: −0.00012. Dropout 0.25: +0.00011 (4/4). Width 768: −0.00012 | Anneal, average and regularise lightly. Capacity is not the bottleneck. |
| 2.7 | Reported AUCs include oracle epoch selection | Fixed-epoch cost on c4, mean single seed over 4 folds: E=4 −0.00008, E=3 −0.00020. Peak step count scales as F^0.48 (v0). Extrapolated FULL peak ≈ 2.4–3.4 epochs: 1,800 steps from K3, 2,600 from V2, at 751 steps/epoch | Judge schedule arms on final weights at a pre-registered budget. `final_epochs=4` is about 0.5–1 epoch too long at 1.54M rows. |
| 2.8 | **The W3 EMA result was confounded** | ema=0.999 lerps from the random init with no warm-up. The init weights' share (0.999^steps) at the EMA's own best epoch is 13% on K1 (ep 7), 10% on V1 (ep 6), 5% on K3 (ep 6), 6% on V2 (ep 5), and 31% on K1 at the raw peak (ep 4). The fold deficits track that share: K1 −0.00066, V1 −0.00019, K3 −0.00005, V2 −0.00006. Per seed, EMA beat the raw best on 4 of 8 runs (V2 s0 +0.00065). EMA also roughly halved the 2-seed gain on V2 (+0.00045 vs +0.00082 raw) | Re-test with a warm-start and a half-life defined in epochs (A0, logged only). Expect a small gain at 2 seeds. The main value is a flatter, refit-safe curve. |
| 2.9 | The NN is only mildly data-sensitive and has no recency effect | On identical rows [1.0M, N), going from 600k to 1.0M fit rows adds +0.00067 for the NN against +0.00163 for XGB. No AUC decay across the 0–42h horizon. K3's lead over K1 is flat across 6h buckets | Refit on FULL (expected +0.0002..+0.0004 over 1.15M rows). Recency weighting has low value. |
| 2.10 | The only residual left is XGB's full prediction | Stacking LR(nn, xgb) adds +0.00047..+0.0006 for v0. It is threshold-shaped, sits in the mid-deciles of top-author rows, and no single feature reproduces it | Inside one NN, only distillation can reach it (C2), and the ceiling is shrinking (2.1). |
| 2.11 | Facts about the PLE implementation | Degenerate bins: 20% at 16 bins, 23% at 32. 175 columns have one value holding ≥ 30% of rows. NaN is encoded as the column minimum for 240 of 245 NaN-bearing columns; only 5 get a flag. There is no linear path. It uses ReLU at d=8, where rtdl recommends d ≥ 24 with ReLU, or version B at d=12 without | Motivates A4, B2 and B3. |
| 2.12 | Runs reproduce bit-exactly | The b32 re-run gave exactly 0.83903, and the W3 EMA run's raw per-epoch AUCs equal b32's | Changes that keep RNG consumption identical give exact paired deltas. Changes that consume `g` reshuffle every later epoch; the existing `corrupt` knob draws its donors from `g`. Rules: put any auxiliary randomness on a separate `g_aux`; create new parameters at the end of `__init__`; and confirm keepers with 0.0003 ≤ Δ < 0.0005 on seeds [2,3]. |

---

## 3. Experiment queue

**Conventions.**
```python
C4 = dict(n_bins=32, k=32)
I  = dict(ema_hl=(0.25, 0.5), save_ep=True)   # A0 logging, no trajectory change; include in every arm from Wave A on
```
- **Cost unit:** c4 takes 2.9–4.1 min per fold (2 seeds, including prep), so about 14 H100-minutes per config. EMA logging adds roughly 20–40%.
- **Wall time:** with `max_containers=8`, an 8-config wave (32 fold jobs) takes about 20–25 min.

### Wave A: cheap knobs or tiny code (launch now, on top of c4)

**A0 `c4i` = dict(C4, ema_hl=(0.25, 0.5, 1.0), save_ep=True)**: the paired reference. It must reproduce 0.83936 exactly.
- **Change:** log per-epoch validation predictions for each seed, plus bias-corrected EMAs with half-lives defined in epochs. Training is unchanged: `deepcopy` consumes no RNG.
- **Offline outputs:**
  - c4's 2-seed AUC at a fixed E = 3 and 4. This is the fair comparator for the WSD arms.
  - Snapshot mean of epochs b−1..b+1.
  - The EMA verdict.
  - The seed-gain table.
```python
# _run_seed, after `steps_ep = ...` (line 395):
emas = [copy.deepcopy(model).eval().requires_grad_(False) for _ in cfg["ema_hl"]]
decs = [0.5 ** (1.0 / (hl * steps_ep)) for hl in cfg["ema_hl"]]          # half-life in epochs -> transfers to FULL
ep_preds = {k: [] for k in ["raw"] + [f"ema{hl}" for hl in cfg["ema_hl"]]}
# after `opt.step(); step += 1` (line 421):
if emas:
    with torch.no_grad():
        mp, w = list(model.parameters()), (1 + step) / (10 + step)       # warm-start: no init-weight residue (fixes W3 confound)
        for e, d in zip(emas, decs):
            torch._foreach_lerp_(list(e.parameters()), mp, 1 - min(d, w))
# per epoch, after `pv = _predict(...)` (line 429):
ep_preds["raw"].append(pv.astype(np.float16))
for hl, e in zip(cfg["ema_hl"], emas):
    pe = _predict(e, G, gva); h[f"auc_ema{hl}"] = _auc(yv, pe); ep_preds[f"ema{hl}"].append(pe.astype(np.float16))
# return ep_preds; in train_fold per seed:
# np.savez_compressed(f"{OUT}/results/{wave}/{name}__{fold}_ep_s{seed}.npz", **{k: np.stack(v) for k, v in ep_preds.items()})
```
- **Expected Δ:** 0 (it is the reference).
- **Cost:** about 20 GPU-min.
- **Compliance:** ok.
- **Follow-up:** if a bias-corrected EMA is ≥ raw on a fold-mean basis, add `ema_use=<hl>` so that early stopping, scoring and `final` use that copy.

**A1 `c4_wsd25` / `c4_wsd30` / `c4_wsd35` = dict(C4, **I, budget_ep=2.5 | 3.0 | 3.5)**: fixed-budget WSD.
- **Mechanism:** a constant LR followed by a short linear cooldown matches or beats cosine schedules (Hägele et al., NeurIPS 2024, https://arxiv.org/abs/2405.18392). RealMLP's ablation found that a constant LR costs +1.8% error (https://arxiv.org/abs/2407.04491). Annealing removes the endpoint SGD noise that drives our seed gain.
```python
# DEFAULT += dict(budget_ep=0.0, decay_frac=0.4, lr_end=0.02)   # budget_ep=0 -> legacy path, bit-identical
# _run_seed, after steps_ep:
total = int(round(cfg["budget_ep"] * steps_ep)) if cfg["budget_ep"] else 0
d0 = int(total * (1 - cfg["decay_frac"]))
def lr_at(step, ep):
    w = min(1.0, (step + 1) / cfg["warmup"])
    if not total: return cfg["lr"] * w * cfg["decay"] ** max(0, ep - cfg["decay_after"] + 1)
    if step < d0: return cfg["lr"] * w
    f = (total - step) / max(1, total - d0)                     # 1 -> 0 over the cooldown
    return cfg["lr"] * (cfg["lr_end"] + (1 - cfg["lr_end"]) * f)
n_ep = math.ceil(total / steps_ep) if total else epochs
# `for ep in range(n_ep):` ; first line of the batch loop: `if total and step >= total: break`
# lines 406-407 -> for pg in opt.param_groups: pg["lr"] = lr_at(step, ep)     (log lr_at(step, ep) as h["lr"])
# line 437      -> if va is not None and not total and bad >= cfg["patience"]: break
# after the loop: score FINAL weights (what the FULL refit can reproduce), keep the oracle as a diagnostic
if total and va is not None:
    auc_oracle = best; best, best_ep, best_pred = hist[-1]["auc"], len(hist), pv
```
- **Judging:** compare final-weights AUC with A0's c4 at E=4 under the keep rule, and require it to be no worse than c4's oracle number by more than 0.0001.
- **Expected Δ:** +0.0002..+0.0006 vs fixed-E c4; about 0..+0.0003 vs c4's oracle number.
- **Cost:** about 16 GPU-min per config; budget runs are shorter than runs to patience.
- **Compliance:** ok. `final_fit` uses the same path with `budget_ep` and ignores `final_epochs`.

**A1b `c4_wsd30_lr2` = dict(C4, **I, budget_ep=3.0, lr=2e-3)**
- **Change:** a higher peak LR under the anneal. TabM's README default is 2e-3; lr 5e-4 hurt.
- **Judging:** vs the best A1 budget, as one change.
- **Expected Δ:** ±0.0003.
- **Compliance:** ok.

**A2 `c4_adinit` = dict(C4, **I, ad_init="normal_chunk")**
- **Mechanism:** draw one N(0,1) scale per (member, feature token) on the first BatchEnsemble adapter. This is the official TabM† init when embeddings come first (https://arxiv.org/abs/2410.24210, https://github.com/yandex-research/tabm). Each member then sees a differently weighted feature set, a soft random-subspace effect. c4's ±1 per input dimension averages out inside each 8-dimensional token.
```python
# END of Net.__init__ (after s.din = din) so every existing init stays paired:
if cfg["ad_init"] == "normal_chunk":
    ch = [cfg["d_ple"]] * D["edges"].shape[0] + [1] * len(D["miss_idx"])      # same order as forward's concat
    if cfg["use_raw_emb"]: ch += [cfg["d_embproj"]] * 14
    if s.bil: ch += [1] * 49
    ch += [1] * 14 + [cfg["d_cat"]] * len(D["card"])
    assert sum(ch) == din
    s.layers[0].r.data = torch.randn(s.k, len(ch)).repeat_interleave(torch.tensor(ch), dim=1)
```
- **Expected Δ:** +0.0001..+0.0004.
- **Cost:** about 0.
- **Compliance:** ok.
- **Reporting:** also report the single-seed Δ and the 2-seed gain (diversity arm).

**A3 `c4_b95` = dict(C4, **I, beta2=0.95)**
- **Change:** `opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"], betas=(0.9, cfg["beta2"]))`, with DEFAULT `beta2=0.999`.
- **Evidence:** RealMLP's leave-one-out puts beta2 0.999 vs 0.95 at +2.0% classification error, its largest single effect. Short runs of about 2k steps with ~100 positives per batch are where this matters.
- **Expected Δ:** −0.0001..+0.0003.
- **Cost:** about 0.
- **Compliance:** ok.

**A4 `c4_tie` = dict(C4, **I, edge_mode="tie")**
- **Change:** re-spend bins lost to tied quantiles on quantiles of the non-modal values. `_prepare` only.
- **Evidence:** `scratch/nn-research/enc_edges.py` measured 23% degenerate bins at 32 bins.
```python
def _edges_tie(Xs, nb, min_rest=200):
    qs = np.linspace(0, 1, nb + 1); E = np.zeros((Xs.shape[1], nb + 1), np.float32)
    for j in range(Xs.shape[1]):
        x = Xs[:, j]; x = x[~np.isnan(x)]
        if x.size < 2: continue
        e = np.unique(np.quantile(x, qs))
        if e.size < nb + 1:                                        # bins lost to ties on mode values
            rest = x[~np.isin(x, e)]
            if rest.size >= min_rest:
                e = np.unique(np.r_[e, np.quantile(rest, np.linspace(0, 1, nb + 3 - e.size)[1:-1])])
        if e.size > nb + 1: e = e[np.round(np.linspace(0, e.size - 1, nb + 1)).astype(int)]
        E[j] = np.r_[np.full(nb + 1 - e.size, e[0]), e]           # pad zero-width bins at the MIN (no "above-max" indicator for drifting test rows)
    return E
# lines 236-240: edges = _edges_tie(Xs, cfg["n_bins"]) if cfg["edge_mode"] == "tie" else <current nanquantile/accumulate code>
```
- **Expected Δ:** +0.0001..+0.0004.
- **Cost:** about +10 s of CPU per fold.
- **Compliance:** ok (fit-window sample only).

**A5 `c4_s6` = dict(C4, **I, seeds=[0, 1, 2, 3, 4, 5])**, run on K3 and V2 only. Not a keep-rule arm.
- **Purpose:** measure the m-seed curve offline (AUC of the mean of the first m seeds, m = 1..6). This sets the final seed count and calibrates the 1/M model.
- **Cost:** about 25 GPU-min.

**A6 (optional filler) `c4_clip1` = dict(C4, **I, clip=1.0)**
- **Change:** `if cfg["clip"]: torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])` after `loss.backward()`. TabM's examples clip at 1.0.
- **Expected Δ:** ±0.0001.

### Wave B: moderate code (re-base on the Wave-A winner, plus any W4 keeper)

The reference for Wave B is "W" = c4 + the winning schedule (+ c4_reg if W4 keeps it). If WSD wins, every Wave-B arm runs in budget mode and is scored on final weights.

**B1 `indep` = dict(W, indep=True)**: independent per-member batches, the TabM paper's main formulation (Sec. 3.4). MIMO (https://arxiv.org/abs/2010.06610) found that shared inputs remove the ensembling benefit.
```python
# Net.forward(s, x, emb, embnull, cats, member_rows=False); line 342 ->
h = torch.cat(parts, 1)
h = h.view(-1, s.k, h.shape[1]) if member_rows else h.unsqueeze(1).expand(-1, s.k, -1)
# _run_seed, when cfg["indep"], replaces lines 401/405/408/414-415:
P = torch.stack([gfit[torch.randperm(len(gfit), device=dev, generator=g)] for _ in range(cfg["k"])], 1)   # (n_fit, k)
for s0 in range(0, len(P), cfg["batch"]):
    ib = P[s0:s0 + cfg["batch"]]                         # (b, k): column m = member m's rows
    xb, eb, nb, cb = _batch(G, ib.reshape(-1))           # b*k rows, row-major -> view(-1, k, .) restores (b, k)
    yb = gy[ib]                                          # (b, k)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg = model(xb, eb, nb, cb, member_rows=True).float()
    loss = Fn.binary_cross_entropy_with_logits(lg, yb)
```
- **Inference:** `_predict` is unchanged, since every member sees the same row.
- **Memory:** 65k rows go through the PLE per step. The z tensor is about 6.7 GB in fp32 and fits on an H100. Fallbacks: `indep_groups=8` (8 permutations, each shared by 4 members) or batch 1024.
- **Reporting:** also report the single-seed Δ and the 2-seed gain. Its gain partly substitutes for seed averaging, so confirm a borderline win at 4 seeds on K3 and V2.
- **Expected Δ:** +0.0002..+0.0006 at 2 seeds.
- **Cost:** about 2× epoch time (about 30 GPU-min).
- **Compliance:** ok (train rows only; inference row-local).

**B2 `pleB8` = dict(W, ple_ver="B", ple_act=False)**, then **`pleB12`** (+ `d_ple=12`) judged vs pleB8.
- **Change:** rtdl version B (https://github.com/yandex-research/rtdl-num-embeddings), with the linear term fed by a saturating quantile-normal value computed from the same fit-window edges, so it cannot extrapolate on drifting columns.
```python
class PLE(nn.Module):
    def __init__(s, edges, d, ver="A", act=True, nan_state=False):
        super().__init__()
        e = torch.tensor(edges, dtype=torch.float32)
        s.register_buffer("left", e[:, :-1]); s.register_buffer("width", (e[:, 1:] - e[:, :-1]).clamp_min(1e-6))
        nf, nb = s.left.shape; s.ver, s.act, s.nb = ver, act, nb
        s.w = nn.Parameter(torch.zeros(nf, nb, d) if ver == "B" else torch.randn(nf, nb, d) * (1.0 / math.sqrt(nb)))
        s.b = nn.Parameter(torch.zeros(nf, d))
        if ver == "B": s.lw = nn.Parameter(torch.empty(nf, d).uniform_(-d ** -0.5, d ** -0.5))
        s.nan_e = nn.Parameter(torch.zeros(nf, d)) if nan_state else None
    def forward(s, x):
        nanm = torch.isnan(x); x = torch.nan_to_num(x, 0.0)
        z = ((x.unsqueeze(-1) - s.left) / s.width).clamp(0, 1).masked_fill(nanm.unsqueeze(-1), 0.0)
        h = torch.einsum("bft,ftd->bfd", z, s.w) + s.b
        if s.ver == "B":
            u = (z.sum(-1) / s.nb).clamp(1e-3, 1 - 1e-3)                              # fit-window CDF position
            h = h + (math.sqrt(2.0) * torch.erfinv(2 * u - 1)).masked_fill(nanm, 0.0).unsqueeze(-1) * s.lw
        if s.nan_e is not None:
            h = torch.where(nanm.unsqueeze(-1), (s.b + s.nan_e).to(h.dtype), h)
        return (torch.relu(h) if s.act else h).flatten(1)
# Net: s.ple = PLE(D["edges"], cfg["d_ple"], cfg["ple_ver"], cfg["ple_act"], cfg["nan_state"])
```
- **Pitfall:** version B combined with ReLU passes zero gradient to the zero-init part. Use `act=False`.
- **Expected Δ:** 0..+0.0006.
- **Cost:** pleB12 adds about +40% to the first-layer matmul.
- **Compliance:** ok.

**B3 `nanst` = dict(W, nan_state=True)**: a learned NaN state per feature, using the B2 class with version A. The `nan_e` zeros consume no RNG, so the pairing is exact. Today NaN reads as the column minimum, so a NaN user bias makes every `lat_*` cross the lowest latent.
- **Expected Δ:** 0..+0.0002.
- **Cost:** about 0.
- **Compliance:** ok.

**B4 `tok05` / `tok10` = dict(W, tok_drop=0.05 | 0.1)**: whole-token dropout on the PLE tokens, the 14 embedding projections and the categorical embeddings.
- **Evidence:** dropout 0.25 was +0.00011 (4/4), so light regularisation helps. corrupt15 was −0.00147, so heavy, label-inconsistent noise hurts; keep p small. Related: Layer 6's embedding perturbation (https://www.cs.toronto.edu/~mvolkovs/Recsys_2023.pdf).
```python
# END of Net.__init__: s.nf, s.tok_p = D["edges"].shape[0], cfg["tok_drop"]
def _tdrop(s, t):                                         # t: (B, n_tok, d)
    if not (s.training and s.tok_p > 0): return t
    return t * (torch.rand(t.shape[0], t.shape[1], 1, device=t.device) >= s.tok_p).to(t.dtype) / (1 - s.tok_p)
# forward: parts = [s._tdrop(s.ple(x).view(len(x), s.nf, -1)).flatten(1)]
#          embedding tokens: s._tdrop(torch.relu(torch.einsum("bvd,vde->bve", ev, s.ew) + s.eb)).flatten(1)
#          categoricals:     parts += list(s._tdrop(torch.stack([e(cats[:, i]) for i, e in enumerate(s.cemb)], 1)).unbind(1))
```
- **Expected Δ:** −0.0002..+0.0004.
- **Cost:** about 0.
- **Compliance:** ok.

**B5 `bs4096` = dict(W, batch=4096, lr=1.4e-3, warmup=150)** and **`bs1024` = dict(W, batch=1024, lr=7e-4, warmup=600)**
- **Change:** batch size with sqrt LR scaling, holding warmup fixed in rows. Only meaningful after A1 picks the budget.
- **Evidence:** CowClip (https://arxiv.org/abs/2204.06240) and Arsen's batch-1024 TabM on this competition.
- **Expected Δ:** ±0.0003. The 4096 arm mainly buys speed.
- **Compliance:** ok.

**B6 `drift01` = dict(W, drift_screen=0.01)**: a hedge judged by a neutral rule (keep if the mean Δ ≥ −0.0001). Test-drift protection cannot be measured in CV, so adopting it is the human's call.
- **Change:** drop the raw columns whose late-fit-window values exceed the early-fit-window maximum. This is a train-only screen; it flags f279/f261/f258/f267/f264 and others. Test shows up to 33% of rows above the train maximum on f279.
```python
# _prepare, after `use = ~const` (line 242), before `del Xs`:
early, late = samp < int(0.6 * F), samp >= int(0.8 * F)
with np.errstate(all="ignore"):
    share = (Xs[late] > np.nanmax(Xs[early], 0)).mean(0)
use &= ~((share > cfg["drift_screen"]) & (np.arange(Xs.shape[1]) < len(keep_num)))
```
- **Expected Δ:** −0.0002..+0.0002 on CV.
- **Compliance:** ok. Decide the screen on train only; never feed the test-side diagnostic into it.

**B7 `mres` = dict(W, ple_groups=(16, 24, 32, 48))**: speculative. Each group of 8 members gets its own PLE resolution, adding representation diversity inside one model. Run it only after A4 and B2 report (it touches the same code).
```python
# _prepare: D["edges_g"] = {nb: <edges at nb>[use] for nb in cfg["ple_groups"]}   (`use` from the 32-bin grid)
# Net: s.ples = nn.ModuleList([PLE(D["edges_g"][nb], cfg["d_ple"]) for nb in cfg["ple_groups"]])
# forward: rest = torch.cat(parts[1:], 1)
#          h = torch.stack([torch.cat([p(x), rest], 1) for p in s.ples], 1).repeat_interleave(s.k // len(s.ples), dim=1)
```
- **Expected Δ:** 0..+0.0005.
- **Cost:** +15–25%.
- **Compliance:** ok.

**B8 (optional) `wdg` = dict(W, wd_groups=True)**
- **Change:** no weight decay on `.r`, `.s`, `.bias`, `ple.b`, `eb` or `head_b`; wd stays unchanged elsewhere.
- **Why:** decoupled wd currently pulls the member adapters (initialised at ±1) toward 0.
```python
nd = [p for n, p in model.named_parameters() if n.endswith((".r", ".s", ".bias", "ple.b", "eb", "head_b"))]
nd_ids = {id(p) for p in nd}
opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in nd_ids], "weight_decay": cfg["wd"]},
                         {"params": nd, "weight_decay": 0.0}], lr=cfg["lr"])
```
- **Expected Δ:** ±0.0002.
- **Compliance:** ok.

### Stack and confirm (Tuesday afternoon)

- Run `stack` = W + all keepers, judged as a whole vs c4.
- Re-run it with seeds [2,3] as a winner's-curse check.
- If the stack changed the diversity profile (B1 or A2 kept), re-run A5's seed curve on it.

### Wave C: architecture / auxiliary bets (only if A and B leave time)

**C1 `muon` = dict(S, muon_lr=0.02)**: Muon on the three shared `LinearBE.lin.weight` matrices, AdamW on everything else.
- **Evidence:** in Gorishniy et al. 2026, Muon beat AdamW on every architecture including TabM, winning 10–12 of 17 datasets (https://arxiv.org/abs/2604.15297, https://github.com/yandex-research/tabular-dl-optimizers). Speculative for AUC on this data.
- **Implementation:** the image pins torch 2.6, so implement Muon inline.
```python
def _ns5(G):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() / (G.norm() + 1e-7); t = X.size(0) > X.size(1)
    if t: X = X.T
    for _ in range(5): A = X @ X.T; X = a * X + (b * A + c * A @ A) @ X
    return (X.T if t else X).float()
class Muon(torch.optim.Optimizer):
    def __init__(s, params, lr=0.02, momentum=0.95, wd=0.0): super().__init__(params, dict(lr=lr, momentum=momentum, wd=wd))
    @torch.no_grad()
    def step(s):
        for gp in s.param_groups:
            for p in gp["params"]:
                if p.grad is None: continue
                buf = s.state[p].setdefault("m", torch.zeros_like(p)); buf.mul_(gp["momentum"]).add_(p.grad)
                u = _ns5(p.grad.add(buf, alpha=gp["momentum"])) * max(1, p.size(0) / p.size(1)) ** 0.5
                p.mul_(1 - gp["lr"] * gp["wd"]).add_(u, alpha=-gp["lr"])
mu = [L.lin.weight for L in model.layers]; mids = {id(p) for p in mu}
opt_m = Muon(mu, lr=cfg["muon_lr"]); opt = torch.optim.AdamW([p for p in model.parameters() if id(p) not in mids], lr=cfg["lr"], weight_decay=cfg["wd"])
# each step: opt_m.param_groups[0]["lr"] = cfg["muon_lr"] * lr_at(step, ep) / cfg["lr"]; opt.step(); opt_m.step(); zero both
```
- **Expected Δ:** −0.0003..+0.0006.
- **Cost:** +10–30% step time.
- **Compliance:** ok.

**C2 `kd_xgb` = dict(S, kd_w=0.2 | 0.4)**: distil sid's row-level XGB using **out-of-block** teacher predictions on the fit rows. In-sample teacher predictions are overconfident.
- **Evidence:** CIKM'20 KD for CTR (https://arxiv.org/abs/2011.04106); privileged-feature distillation (https://arxiv.org/abs/1907.05171).
- **Teacher job (sid's path, needs GPU there):** split [0,F) into 4 time blocks, train the fold's XGB on 3 and predict the 4th, and save `teacher/xgb_{fold}_fit.npy`. FULL uses the same scheme over [0,N).
```python
gT = torch.from_numpy(np.load(f"{OUT}/teacher/xgb_{cfg['fold']}_fit.npy")).to(dev)        # indexed by train row
kd = Fn.binary_cross_entropy_with_logits(lg, gT[idx].clamp(1e-4, 1 - 1e-4)[:, None].expand_as(lg))
loss = (1 - cfg["kd_w"]) * loss + cfg["kd_w"] * kd
```
- **Expected Δ:** 0..+0.00025, bounded by the c4 blend gain (2.1). It lowers the NN+XGB blend Δ, so report both.
- **Compliance:** ok only with a row-level teacher (no request features), out-of-block on train, and **never** on test rows.

**C3 `cphase` = dict(S, corrupt=0.1, corrupt_epochs=1, corrupt_groups=True)**: a gated corruption phase followed by a clean fine-tune.
- **Evidence for:** Rubachev et al. 2022 (https://arxiv.org/abs/2207.03208) show that corrupting without a clean fine-tune can fall below the baseline, which is exactly what corrupt15 did.
- **Gate:** run only if B4 (token dropout) is ≥ neutral.
```python
g_aux = torch.Generator(device=dev); g_aux.manual_seed(10_000 + seed)    # keeps g's batch order paired
if cfg["corrupt"] > 0 and ep < cfg["corrupt_epochs"]:                     # replaces lines 409-412
    donor = gfit[torch.randint(len(gfit), (len(idx),), device=dev, generator=g_aux)]
    m = (torch.rand((len(idx), n_grp), device=dev, generator=g_aux) < cfg["corrupt"])[:, gid]   # |Spearman r|>0.9 groups (fit sample) masked together
    xb = torch.where(m, G["X"][donor], xb)
```
- **Expected Δ:** −0.0005..+0.0005.
- **Compliance:** ok (train rows only).

### Interactions and conflicts

- **Endpoint-noise reducers overlap.** A1 (WSD), the A0 EMA and snapshot averaging all reduce endpoint noise. Judge EMA on top of the WSD winner and expect the gains to overlap.
- **Diversity arms partly substitute for seeds.** A2, B1 and B7 are diversity arms, so report the single-seed Δ and the 2-seed gain for each. A winner at 2 seeds may shrink at 8. A2 and B1 work by independent mechanisms, so test them stacked.
- **Several arms touch the PLE.** A4, B2, B3, B4 and B7 all modify it. Run each vs W, then stack. B7 waits for the A4 and B2 code to settle. A2's chunk list reads `cfg["d_ple"]`, so it adapts to B2's d.
- **B5 depends on A1.** Batch size and LR only make sense once the budget is fixed, and B5 must use the A1 budget in epochs.
- **B4 and dropout are the same mechanism.** B4 overlaps with dropout 0.25 (W4 c4_reg). If c4_reg is kept, judge B4 on top of it.
- **Muon and the optimiser arms conflict.** Run C1 on the final optimiser config and do not stack it with A3 untested.
- **C2 and the blend trade off.** C2 trades blend diversity for standalone AUC; tell the blend owner.
- **RNG pairing.** Auxiliary randomness goes on `g_aux`; new parameters are created at the end of `__init__`. Inherent RNG changes (B1's permutations, B2's init) add about ±0.0002 of per-fold seed noise, which is why keepers need confirmation.

---

## 4. Final-model protocol

1. **Freeze the config** on Tuesday around 22:00 IST: the stack of keepers, verified vs c4 and confirmed on seeds [2,3].
2. **Choose the training length (steps).**
   - **If WSD is kept:** pick a per-fold best budget E*(F) from the A1 grid. Scale to FULL with epochs ∝ F^−0.52 (peak steps ∝ F^0.48). Back-test the rule: choose on K1+V1, predict K3+V2, and accept the rule if the regret is ≤ 0.0001. Expect about 2.5–3.0 epochs, i.e. 1,900–2,250 steps at batch 2048 (751 steps/epoch).
   - **If WSD is not kept:** use the legacy schedule with `final_epochs=3`, not the DEFAULT 4 (§2.7). Use bias-corrected EMA weights if A0 shows EMA ≥ raw.
3. **Train 8 FULL seeds** and average their probabilities. Each seed trains in about 1 min at k32; preprocessing is shared and takes about 4 min. That is about 15 GPU-min in total, for an expected +0.0003..+0.0005 over 2 seeds.
4. **Optional fold members (+0.0001..+0.0002).**
   - Add `predict_test` to `train_fold` (`_prepare(F, cfg, "te")`, which is already train-fit) for the final config's K3 and V2 runs.
   - Weight them 0.7 FULL / 0.3 fold models, after back-testing the weights on rows ≥ 1.15M with K1/V1/K3 as analogues. The measured analogue: 0.5·K3 + 0.25·(K1+V1) gave +0.00017 over K3 alone.
   - **Caveat:** under the legacy loop, `final` is the model 2 epochs *past* the peak. Use WSD, or snapshot the state_dict at the best epoch.
5. **Checks.**
   - Keep the existing row-order-invariance and train/test name/cardinality asserts.
   - The mean test prediction should be about 0.05–0.06, in line with the fold-valid means.
   - corr(FULL mean, fold-model mean) should be ≥ 0.98.
   - Record the sha256 and a LOG.md entry.
   - Average probabilities only; never ranks.
6. **Hand-off.** Test predictions go to the merge/blend owner. Siddhant submits; agents never do.
7. **Ops.**
   - If Modal returns a spend-limit or disabled-workspace error mid-wave, **pause and ask Siddhant to sign into another account** (his offer this session).
   - Never drop folds (W1 lost V2 that way), and never switch accounts on your own initiative.
   - Plan total ≈ 9 H100-hours (Wave A about 3, B about 3.3, stack and confirm about 1, C about 1.2 plus sid's teacher fits, final about 0.5). That is roughly $35–40 at Modal's ~$4/h H100 list price; check current pricing.
8. **Timeline (IST).**

   | When | Step |
   |---|---|
   | Mon ~19:00 | Implement A0–A4 in one commit and launch Wave A |
   | Mon ~22:00 | Wave A verdicts; W4 verdicts also in hand |
   | Tue 09:00–13:00 | Wave B |
   | Tue 14:00–18:00 | Stack and confirm; Wave C if time allows |
   | Tue ~22:00 | Freeze the config and back-test the refit rule |
   | Wed morning | FULL refit and checks |
   | Wed ~14:00 | Hand off (deadline 23:59) |

---

## 5. Rejected ideas

**Banned by the prize rules**
- Any request-level loss, batching, listwise loss, slate feature or teacher (banned).
- SSL, pseudo-labelling or distillation on test rows (banned).
- Test-time statistics, BatchNorm or TTA over test rows (banned).
- Rank blending (banned; average probabilities only).

**Already tested on this data and dead**
- **All-pairs RankNet / BPR aux loss:** W2 pair03 was −0.00025 (worse on 4/4), and all-pairs has the same expected gradient. Probes show no cross-regime misordering. Use it only as a spare-slot filler at w ≤ 0.1.
- **Full-epoch feature corruption (corrupt15):** −0.00147 (4/4). C3 is the only gated remnant.
- **ID tables (ids):** −0.00003. Author/item/f20/user TE, counts and embedding-cluster TE probe ≤ 0, and W4 c4_sidte already covers them.
- **Learned bilinear / PairBilinear / DLRM dots:** bil16 −0.00048 (4/4); the probe shows no interaction residual.
- **True-pair Hadamards:** this is W4 c4_eng2, already in flight; do not duplicate it. Probe −0.00105..−0.00005.
- **Regime embedding / RegimeScale / PEPNet gates / per-regime head:** top_flag +0.00003; offset optimum 0.
- **Wider MLP (w768):** −0.00012.
- **Uniformly lower LR (5e-4):** −0.00012.
- **d_ple 16 with ReLU:** +0.00002. The width alone is not the lever.
- **EMA 0.999 without warm-start:** confounded and superseded by A0.
- **noemb:** neutral (+0.00012, 3/4). Only worth taking for speed, which is not needed (a FULL seed takes about 1 min).

**Low value or no evidence at our scale**
- **LibAUC AUC-M + PESG:** no tabular/CTR evidence, adds a dependency, and the pairwise family already failed here.
- **Focal loss:** the same "up-weight hard negatives" direction as pair03, with no AUC evidence.
- **Label smoothing, alpha / pos_weight:** smoothing compresses the ranking; reweighting is roughly AUC-invariant.
- **Mixup / CutMix:** soft labels blur ranking at 5% positives, and there is no CTR evidence.
- **R-Drop:** 2× cost and no tabular evidence.
- **Born-again self-distillation:** 2× the pipeline, and it loses to plain seed ensembles (https://arxiv.org/abs/2206.08491).
- **Mean-teacher term:** needs a corrupted view, and the corruption family failed.
- **SCARF / contrastive or rec+sup aux inside TabM:** 2× cost, corrupt15 was negative, gains are near zero at our row count (Rubachev 2022), and the Layer-6 contrastive transformer is already claimed in `work/transformer`.
- **FinalMLP two-stream, FT-Transformer-lite token attention:** no interaction residual left (2.4), and the attention bet belongs to the transformer claim.
- **DCN-v2 / GDCN cross network:** ranks no better than an MLP on time-split industrial data (TabReD: DCNv2 average rank 7.6 vs MLP 5.0, https://arxiv.org/abs/2406.19380).
- **PCA / LR summaries of block 313–622, lag ratios, rational denominators, hour:** residual probes −0.0003..−0.0011.
- **Recency weights / recent-data cooldown:** no horizon decay, and more data beat recency (2.9).
- **Target-aware tree bins:** they tie quantile bins on large data (Gorishniy 2022), and Arsen saw no gain here.
- **RealMLP per-feature scaling gate:** redundant, because LinearBE's first adapter `r` is already a learnable per-member, per-dimension scale.
- **Univariate dead-column pruning:** a univariate screen. Dropping 448 raw dims moved AUC only +0.00012.
- **MEDA embedding re-init / front-end freeze:** the evidence comes from sparse-ID tables, which this model does not have; the WSD cooldown targets the same late-epoch drift.
- **Schedule-Free AdamW:** a new image dependency. WSD covers the any-time and refit needs; revisit only if WSD fails.
- **k-member pruning:** marginal gain and no time for it.

**Files read for this synthesis (none modified):**
- `~\Downloads\ML-Competitions\sharechat-recsys\work\nn-pipeline\nn_modal.py`
- `~\Downloads\ML-Competitions\sharechat-recsys\work\nn-pipeline\configs.py`
- `~\Downloads\ML-Competitions\sharechat-recsys\work\nn-pipeline\results\W2_summary.md`
- `~\Downloads\ML-Competitions\sharechat-recsys\work\nn-pipeline\results\W3_summary.md`
- `~\Downloads\ML-Competitions\sharechat-recsys\work\nn-pipeline\results\W3\*.json`, the per-epoch histories behind §2.5–2.8
- The supporting probe scripts and outputs from the research angles, in `~\Downloads\ML-Competitions\sharechat-recsys\scratch\nn-research\`
