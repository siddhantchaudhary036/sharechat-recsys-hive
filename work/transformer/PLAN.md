# transformer — GPU run plan (nothing launched; waiting for a Modal account from Siddhant)

Free local checks before any GPU spend: `smoke_cpu.py`, `test_resume.py`, `test_wrapper.py`, and the proxy `proxy_cpu.py` (usage in each docstring).

## What made Layer 6 win, and whether it transfers here

| Layer 6 lever (logloss, their val) | Mechanism | Transfers here? |
|---|---|---|
| Transformer over feature tokens, supervised only: XGB 0.3582 → 0.3471 | attention learns feature interactions trees approximate with many splits | partly. Here a NN already beats XGB (TabM +0.0073 AUC on walk-forward). The open question is whether attention adds to TabM, not to XGB |
| Joint contrastive SSL: 0.3471 → 0.3297 (the big win) | regulariser: without it their Transformer overfit after epoch 3 | yes, the same symptom exists here: TabM peaks at epoch 3 (bins32 K3: 0.8362 → 0.8390 → 0.8382). SSL should let a bigger model train longer |
| Feature corruption was the strongest single op (0.3417) | robustness to noisy / drifting inputs | likely: 72 h of data, walk-forward valid windows, the drift EDA quantifies it. Note nn-pipeline's `corrupt15` as SUPERVISED augmentation hurt TabM (−0.0015). Layer 6 also saw only +0.002 for supervised+aug; the gain came from the contrastive loss |
| Refit on all 21 days, 5-seed blend | variance | yes: `final_fit`, multi-seed in one job |

Our data differs: 795 numeric inputs (theirs ~80 features), no ID categoricals (they're banned/dead here), 1.0–1.5 M fit rows (theirs 3.4 M). So the token count is kept at ~81 by grouping columns. Group quality is an open design choice, which `eda_tokens.py` measures.

## Local evidence so far (CPU, no GPU spent)

- **Code verified:** a run killed after an epoch checkpoint and resumed is bit-identical to the uninterrupted run (`test_resume.py`; SSL and supervised modes, kills mid-joint, at the joint→finetune boundary, mid-finetune). The CPU smoke (60k real rows) passes all three modes, with row-order invariance. The `bin` encoding matches numpy on 100% of entries.
- **Tiny-scale learning curves (42k fit rows, d 32, 2 layers; NOT a verdict):** supervised-only 0.764 after 2 epochs, SSL 0.665 → finetune 0.699 after 2+1 epochs. The contrastive loss (~6) outweighs the BCE (~0.2) early, so SSL needs its epoch budget (Layer 6 ran ~15). `tf_a8` hedges with less contrastive weight.
- **`eda_tokens.py`** (fit window K1, 150k rows, train only):
  - **Token coherence:** contiguous 16-column chunks have within-token |ρ| 0.503 (random pair 0.185). Correlation clusters reach 0.651 at the same token budget (`corr24`: 83 tokens vs 81) and 0.799 with 127 tokens (`corr74`).
  - **Drift:** 34 columns (588–622, 518/522/523) drift 0.15–0.24 early-vs-late with |AUC−0.5| < 0.03. `tf_nodrift` drops them. feature3 (hour) is kept; its "drift" is just hour composition.
  - **Bins:** 22/581 columns have < 32 distinct values. Harmless.

### Second local pass (before any GPU): what a 4-core laptop CPU could settle

- **End-to-end test of the Modal wrapper** (`test_wrapper.py`) on a fake local volume: jobs, blends, early kills, the final-fit CSV, and an idempotent relaunch. It found a **latent crash in the final fit**. `_cat_map` (verbatim from nn-pipeline) sized its lookup table from the test codes only, so a test part whose max code is below a kept train code indexes past the table. Fixed; outputs are identical wherever the old line ran.
- **The segfault is explained:** it is the Windows commit limit (3.9 GB free), not a code bug. The PLE step built three 1.7 GB temporaries per 16k-row predict chunk. It now builds one buffer in place (no grad is needed) and casts once to bf16, which on the GPU also saves memory passes. Resume is still bit-identical.
- **Cost model:** training costs 294 MFLOP/row supervised and 589 MFLOP/row SSL (fwd + bwd), i.e. 0.3 / 0.6 PFLOP per 1M-row epoch. That is seconds of H100 compute, so **prep (~2 min here, ~4 min on Modal) and per-container overhead dominate the bill**. Hence:
  - **One GPU container per launch** (`run_jobs`), with prepared data reused across jobs on the same fold. There is no CPU queue container any more, which is also stricter on the serialization rule.
  - **Right-sized reservation:** 4 CPU and 48 GB instead of 8 CPU and 96–128 GB. Modal bills max(request, use), and the measured peak host RSS is 13 GB.
  - **Retries on preemption** (`modal.Retries(2)`): the idempotent skip plus per-epoch checkpoints make a retry resume, not restart.
  - **Early kill:** absolute `floor`s for T1; `KILL_REF` for T2 arms (more than 0.002 under the T1 winner's curve for 2 epochs → stop).
- **CPU proxy** (`proxy_cpu.py`: d 64, 3 blocks, 120k fit / 60k valid rows of K3, anchored on the same rows to XGB 0.8348 and TabM-v0 0.8394). Results go to `results/proxy_T1.json` and the LOG. It is weak evidence by design (see the docstring).

## Decision rules (fixed before the runs; AGENTS.md greedy rule, steering sync 2026-11-23 21:45)

- **Screen, one fold:** T1 compares `tf_sup` and `tf_ssl` on K3 (Layer 6's central ablation). The winner continues only if it is viable on K3: standalone ≥ TabM − 0.004 (TabM b32 K3 0.83972), or a positive 3-way blend Δ.
- **Champion = 4 folds:** the T1 winner runs K1, V1 and V2. Its 4-fold OOF is the path champion and the blend-contract leg.
- **Greedy, one change at a time:** each challenger is one change on top of the current champion, run on all 4 folds. It is adopted only at **≥ +0.0003 mean and ≥ 3/4 folds up**. The next challenger is built on whatever is champion then, so challengers are never run as a parallel set. `KILL_REF=<champion>` stops a challenger fold that trails the champion's curve by > 0.002 for 2 epochs.
- **Snapshot averaging is free:** every run also scores the mean prediction of the last 2/3 epochs (`auc_snap`). It replaces best-epoch preds under the same +0.0003 / 3-of-4 rule, at no GPU cost. If adopted, the final fit uses `final_snap=k`.
- **Blend value is reported, not decided here:** `collect.py` prints the 3-way Δ (Transformer + TabM + XGB); the merge path picks the weights.

## Run order (one GPU job at a time; one container per launch; checkpointed every epoch)

| Step | What | Purpose | H100-equivalent time | Cost at H100 |
|---|---|---|---|---|
| P | `PREP` (CPU-only `prep_cache`): K3 first; K1/V1/V2 and FULL tr/te later | the ~4 min numpy prep runs on a CPU, not at the GPU rate | 0 GPU (~4 min CPU each) | ~$0.05 each |
| T0 | `smoke` on **L4** | crash check; sec/epoch and peak GPU GB on the cheapest card → GPU choice, logged (COMPUTE.md right-sizing) | ~3 min on L4 | ~$0.05 |
| T1 | `tf_sup` → `tf_ssl` on K3, on the chosen GPU | the go/no-go | ~20 min | ~$1.5 |
| T1b | winner on K1, V1, V2 | path champion, 4-fold OOF | ~30 min | ~$2 |
| G1–G3 | challengers, one per launch: `tf_corr24` → `tf_nodrift` → `tf_a8` (only if SSL won) | greedy 4-fold steps | ≤ ~32 min each, less with kills | ≤ ~$2 each |
| F | `final_fit` of the champion, 3 seeds, `final_snap` from CV | test predictions (never submitted by us) | ~45 min | ~$3 |

**The go/no-go answer costs P + T0 + T1 ≈ $1.6.** Stop there if the transformer is < TabM − 0.004 standalone and adds no blend Δ. Each later step is a separate decision with its own cost line. Times are FLOP-based estimates (±2–3×); T0 replaces them with measurements. Hive blend cut-off: OOF + test preds by Wed 25 Nov 12:00 IST.

**GPU choice (COMPUTE.md: cheapest card that fits).** On device: data ~6.3 GB (X fp32 4.9 GB, embeddings bf16 1.4 GB) plus ~12–14 GB of SSL activations at batch 4096 (estimate), so 24 GB L4 should fit. The job is memory-bandwidth-bound: H100 has 11× L4's bandwidth for 4.9× the price, so per epoch the H100 may well be cheaper. T0 measures L4 sec/epoch, and we switch (`TF_GPU=H100`, redeploy) only if the measured L4 $/epoch is higher than the H100 projection. Logged either way.

## Commands (from work/transformer/, after Siddhant names the profile)

```
$env:MODAL_PROFILE="<profile>"; $env:MODAL_IMAGE_BUILDER_VERSION="2025.06"; $env:TF_GPU="L4"
modal deploy tf_modal.py
python launch.py PREP K3                              # CPU-only prep cache; wait for it to finish
python launch.py T0 smoke                             # L4: sec/epoch + peak GB -> pick the GPU, LOG it
python collect.py T0
# (if switching: $env:TF_GPU="H100"; modal deploy tf_modal.py)
$env:DRY="1"; python launch.py T1 tf_sup tf_ssl; Remove-Item Env:DRY   # check the job list
python launch.py T1 tf_sup tf_ssl
python collect.py T1
$env:FOLDS="K1,V1,V2"; python launch.py PREP K1 V1 V2; python launch.py T1 <winner>   # champion folds
$env:FOLDS="K1,V1,K3,V2"; $env:KILL_REF="<champion>"; $env:REF_WAVE="T1"; python launch.py G1 tf_corr24
```

The new workspace needs the volume first: raw parquet, sid's array cache, nn-pipeline `build_extra` time features, the XGB and TabM fold-pred refs. `work/nn-pipeline/setup_workspace.py` does that for nn-pipeline; the TabM refs (`/vol/nn/results/W2/bins32__*_va.npy`) must be copied from the modal-acct-s volume (still readable while disabled) with `modal volume get` / `put`.
