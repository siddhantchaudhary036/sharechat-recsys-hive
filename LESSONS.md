# Lessons

Distilled lessons, written the same day they are learned. One short section
per lesson: what happened, what it cost or gained, the rule it leaves behind.
The final postmortem lands here at the end of the competition.

## Verify the handle before you trust the status (2026-11-23)

Kernel status checks against a guessed slug returned 403 for hours and
were read as "still running"; the kernels had in fact errored within
minutes (the real slugs are title-derived). The first verified submission
landed ~7 hours later than it should have.
Rule: a status is only as good as the identifier behind it. Confirm the
exact slug/ID from the creation response before the first poll, and treat
any error response as "unknown — investigate", never as "running".

## "Running" is a claim that needs its own check (2026-11-23)

Overnight, all progress sat behind one assumed-running job with no
independent completion check, so a dead pipeline looked alive for hours.
Rule: every long-running job gets a scheduled independent check. A job
that stays "running" past its expected runtime is treated as failed
until a log or output proves otherwise.

## Budget memory before writing the training script (2026-11-23)

Pandas on the full 624-column parquet OOM-killed twice: a local probe on
the 6 GB VM and Kaggle kernel v1b ("Killed" mid-training). The
numpy-first float32 loader (column-wise conversion, no object columns)
is what got v1d through in 711s.
Rule: estimate peak memory from shape × dtype before choosing the
loading pattern; on wide parquet, load column-wise into typed arrays.

## Smoke-test the exact submission path early (2026-11-23)

The documented multipart submit endpoint returned 404 and blobs/upload
500; the RPC flow (submit2.py) worked. Kernel push likewise rejects a
bare slug — it needs username/slug. Kernel output download URLs need no
auth header.
Rule: the first real artifact goes through the real submission path as a
smoke test. Keep the client that demonstrably works; do not trust a
docs-only flow.

## A file does not exist until it is in the canonical clone (2026-11-23)

Twice, STATUS.md described work as ready (v3 script, submit2.py) that
existed only in VM staging and not in the Lenovo clone the hive reads.
Rule: work product lands in the canonical clone and is pushed before
anyone reports it as ready; status claims name the commit.

## Serialize only what shares a scarce resource (2026-11-23)

The Kaggle line ran strictly one kernel at a time (711s+ per run, v2
20+ min) while the Lenovo, Modal, and Kaggle GPU sat idle.
Rule: parallelize independent runs across machines from the start;
serialize only jobs that contend for the same scarce resource.

## A score exists only when read back (2026-11-23)

v1's 0.81604 counted only after the submissions API readback showed it
complete. The same readback later caught an already-submitted file and
saved a daily submission slot.
Rule: before submitting, check the submissions list; after submitting,
verify the score from the API readback, not from the submit response.

## Tail-OOT flatters exactly the legs that fail on public (2026-11-23)

Two independent OOT-to-public inversions in one day: v2 (TE) OOT 0.87338
scored public 0.79559; the GBDT+NN blend's NN leg had OOT 0.82738 yet the
blend scored public 0.80820, below the GBDT-only blend 0.81647. The tail
of the train window shares drift structure with itself that the test
window does not.
Rule: tail-OOT is a screening number only. Wins are decided on the
time-blocked K-fold CV fold MEAN (work/cv/cv_harness.py); blend weights
come from multi-fold OOF predictions, never from tail-OOT comparisons.

## Prediction diversity is not evidence of transfer (2026-11-23)

The NN v1 leg was genuinely diverse (Pearson corr 0.789 vs v1, against
0.982 for local1) and still dragged the public blend down. Diversity
measured on the train window says nothing about which leg survives the
time shift to the test window.
Rule: a diverse leg earns blend weight only after its OOF predictions
win inside the time-blocked CV pool (Caruana-style greedy selection on
OOF), not from correlation plus a tail-OOT score.

## An app ID is not an attribution (2026-11-23)

The 12:32 grind entry reported zoo2 xgb/cat SMOKE legs as "still
running" based on two ephemeral Modal apps created 12:21/12:23. The
12:37 entry corrected it: those apps were FE wave-2 modal_cv runs (their
launch logs named the mounts and app IDs); the zoo legs had produced no
output and no identifiable app.
Rule: before reporting a job as running, match the app/kernel to the
job by its own launch log or output path - creation-time coincidence is
not attribution. An unverified "running" is reported as unknown.


## A capped model makes every feature look neutral (2026-11-23)

LightGBM got the user/item/author IDs as native categoricals and
early-stopped at 38-69 trees. Nine FE configs on it landed 0.82033-0.82077,
and passes #2-#3 declared the feature surface saturated and closed it. XGB
(IDs as plain codes, hundreds of rounds) scored the same F1 features +0.0104
CV, and correct-pair embedding crosses then added +0.0061 on 4/4 walk-forward
folds. An afternoon of ablation produced verdicts about the model, not the data.
Rule: before declaring a feature surface saturated, check the model is not the
cap: look at best_iter, and score the same features with a second model family.

## Test the structural assumption before closing a feature family (2026-11-23)

"Embedding geometry is useless, raw dims win" was measured on diagonal
user/video pairs (26-40 ... 32-46), univariate AUC 0.51-0.55. The real pairs
are off-diagonal: dot(32,43) 0.709, dot(30,46)+f37+f53 0.779. With the right
pairs, crosses became the biggest verified feature gain, and the raw 448 dims
became neutral (XGB: dropping them +0.00038; NN: removing them +0.0001).
Rule: when a structured feature family looks dead, check the pairing/units
assumption with a cheap univariate scan before writing the lesson.

## One fold contract per blend (2026-11-23)

By evening the hive had two incompatible CV schemes: the 5-block harness
(cv-pipeline, gbdt-zoo) and the 4-fold walk-forward (sid/ XGB, nn-pipeline).
The zoo's best leg (xgb_f1_a, CV 0.83085) and its OOF pool cannot be blended
with the walk-forward legs without re-running them.
Rule: agree the fold contract before legs for one blend fan out, and record
which contract every OOF file belongs to.

## A spend limit is a scheduled failure (2026-11-23)

Two Modal workspaces hit their spend limit mid-run: siddhantchaudhary036
(~12:25) and modal-acct-a (~16:11). The second killed the NN's V2 fold.
Rule: one path per account where possible, check the balance before a wave,
and write each job's result to the volume as it finishes, so a dead account
costs one job, not a wave.

## Two model families on one feature view converged (2026-11-23)

On the same walk-forward folds, sid's XGB (base+emb_cross, 0.83816) and the
TabM NN (v0 0.83848) ended up nearly identical. On K3 both score ~0.876 on
the top author and ~0.808 on the rest. NN v0 vs XGB base has rank corr
0.966-0.969, and their best blend adds +0.0004-0.0006. This is history to
weigh, not a directive.
Rule: judge a new leg by its rank correlation and blend delta against the
pool on the same folds, not by its standalone AUC.

## Pairwise ranking losses lose to BCE for this NN (2026-11-24)

Two forms were measured on the walk-forward folds:
- an add-on softplus pair loss (`pair03`): −0.00025, worse on 4/4 folds;
- the CIBMTR-HCT recipe, all-pairs margin hinge as the MAIN loss + BCE at 0.27 (`c4_hct`): −0.0008 on V2, worse in every time sextile.

The loss sits in the low/mid score deciles. A margin hinge stops pushing pairs that are already separated, so the order among the many low-score rows decays, and AUC counts those pairs. With 1.5M rows and 5% positives, BCE already ranks well. The two predictions correlate 0.99, so a pairwise model adds no diversity either.
Rule: treat pairwise / AUC-surrogate losses as a low prior for large, imbalanced CTR-style data; screen them on one fold before spending more.
Update 2026-11-25 (LOG hct-odst 10:50): the whole HCT network ported near-verbatim (ODST soft trees + hinge + aux + SWA) scored V2 0.83659. Its BCE twin scored 0.83646. Both got 0 Caruana weight. The HCT gain came from metric/loss fit on small censored data and does not carry over.

## Git Bash rewrites absolute paths in env vars passed to native programs (2026-11-24)

On this Windows machine, `NN_OUT=/vol/nnp modal deploy ...` from Git Bash baked "C:/Program Files/Git/vol/nnp" into the Modal image. The job ran in the wrong directory and failed. MSYS_NO_PATHCONV does not cover env values.
Rule: run Modal deploys that pass container paths from PowerShell, and assert container paths at import.

## Measure host RAM before sizing a container or choosing Kaggle (2026-11-24)

nn-pipeline's fold prep peaks at 25.2 GB host RAM, not the ~13 GB measured for the transformer's prep, and the GPU peaks at 11.8 GB. A Kaggle T4 machine (~29 GB RAM, 16 GB GPU) is borderline for it; a 32 GB Modal container is fine, and final_fit (train + test) needs more.
Rule: log ru_maxrss and torch.cuda.max_memory_allocated per job, and size from the measurement.

## Superseded heuristics (dreaming pass #5, 2026-11-24)

These are history, kept so no one re-applies them:
- **"Serialize only what shares a scarce resource… parallelize from the start" (day 1).** Superseded by the human's hard serialization rule (23 Nov), and #46 broke it. On 24 Nov Siddhant allowed 1 GPU per Modal workspace (transformer #55) and 2 GPUs on modal-acct-k for nn-pipeline. COMPUTE.md still says 1 in total; his note decides.
- **"Wins are decided by work/cv/cv_harness.py folds".** That harness is dead. The merge contract is the walk-forward K1/V1/K3/V2.
- **"One path per account"** (spend-limit lesson). Still a good default, but transformer and nn-pipeline share modal-acct-k by the human's choice. Each job checkpoints per epoch, so a kill costs one epoch.
- **Past-only / honest target encoding as a lever.** Past-only TE was neutral (+0.00020, #25), honest TE costs −0.013 (#37), and NN W4 TE / count blocks were neutral to negative.

## A Modal "pending" status can be stale; never cancel a call on it (2026-11-24)

The transformer's T1 call showed `InputStatus.PENDING` with no task id for ~15 min, so it was cancelled to redeploy
with a GPU fallback list. In fact an L4 had picked it up 3 min earlier: the cancel landed in the middle of
`import torch`, and the relaunch reused that warm container, where every `import torch` then failed ("Trying to
override a python impl ... aten::broadcast_tensors") followed by SIGSEGV. Cost: ~4 L4-minutes plus 20 min wall-clock.
Rule: check `modal container list` (not the call graph) before concluding a call is unscheduled; prefer letting a
queued GPU call wait over cancelling it; import heavy libraries at container start (module level under
`if not modal.is_local()`), never first inside an input; give GPU functions a cheapest-first fallback list
(`gpu=["L4","A10G","L40S"]`) so capacity gaps do not stall a queue.

## A better single model can make a worse seed ensemble (2026-11-24)

On the TabM NN, a WSD cooldown raised every single seed by about +0.0004 AUC (final weights, no epoch peeking). But the seed-pair logit correlation rose from 0.988 to 0.996, so the 2-seed ensemble LOST 0.00015-0.00018, and 4 annealed models still trailed 2 un-annealed ones. The un-annealed endpoint noise is what made the seeds diverse.
Rule: when the deliverable is a seed/bag average, judge changes on the ensemble and log the member correlation; never adopt on seed means.

## The cheapest GPU per hour is not the cheapest per epoch (2026-11-24)

The TabM NN (32 members, 6.7k-wide first layer, batch 2048) ran 101 s/epoch on an L4 vs 15.4 s on an H100. That is 6.6x, more than the 4.9x price gap, so the H100 is about 2x cheaper per epoch all-in. Large elementwise tensors make the model memory-bandwidth bound.
Rule: size by a measured epoch on the candidate cards (the steering protocol), not by $/hour.

## Two seeds are not enough to rank configs whose gap is below 0.0003 (2026-11-24)

On V2 the same TabM config scored 0.84006-0.84046 across its 6 two-seed pairs. One pair made a WSD schedule look −0.00018 worse; over all pairs the configs tied at M=2, and at M=4 the gap was −0.0002.
Rule: compare arms on paired seeds. For sub-0.0003 effects, or anything that changes seed diversity, measure M=4 before deciding.

## An early-stopped CV score is not what the final refit can reproduce (2026-11-24)

The TabM champion's 2-seed V2 score (0.84046) picked each seed's best epoch on the validation set (epochs 6 and 3). Training each seed to a fixed length, as a full-data refit must, gives 0.8401. A snapshot average of epochs 2-5 gives 0.84036 at no extra cost. Oracle selection also flatters ensembles, because members stopped at different epochs look diverse.
Rule: score every arm the way the final model will run (fixed budget / snapshot), save per-epoch predictions, and treat early-stopped "best epoch" numbers as diagnostics only.

## Many tricks that help one model vanish in a 4+ seed ensemble (2026-11-24)

On the TabM NN, snapshot averaging (+0.0002 at M=2), WSD annealing (+0.0004 per seed) and NCL all came to ≈0 or below once 4 seeds were averaged. They reduce the same variance that seed averaging removes. Judge such tricks at the ensemble size the final model will use.

## Adapter init that makes BatchEnsemble members differ per feature helped where loss tricks did not (2026-11-24)

TabM's documented init draws one N(0,1) scale per (member, feature token) on the first adapter, instead of ±1 per input dimension. On V2 it gave +0.00023 for the 2-seed ensemble at fixed E=4, better in 6/6 time slices, with seed diversity unchanged. Loss-side tricks (pairwise, NCL, aux head) were all neutral or negative. 4-fold test pending.

## For a high-variance GBDT, variance levers beat new features (2026-11-24)

sid/ XGB stopped at ~80-100 rounds (eta 0.1), and averaging 5 seeds was worth +0.003 on its own (W0). In the greedy round on 4 folds, num_parallel_tree=3 gave +0.00105 and depth 8 -> 6 gave +0.00015. Every new feature block tested on top (counter rates, lag-28 diffs, dates, embedding norms) gave -0.00003..+0.00005, and so did the research's strongest univariate signal, latent sums (AUC 0.779), at only +0.00027. Deeper or leaf-wise trees lost 0.0014-0.0024.
Rule: when best_iter is short and seed averaging alone moves the score, test variance reducers (forests, shallower trees, lower eta, bagging) before more features. A strong univariate feature adds little once its inputs are already in the matrix.

## Sub-bar gains that are consistent across folds add up (2026-11-24)

lr 0.05 (+0.00026, 4/4) and latent sums (+0.00027, 4/4) each missed the +0.0003 bar. Adopted together (Siddhant's call), they measured +0.00052 jointly, i.e. additive. nn-pipeline's adapter init (+0.00025, 4/4, 8/8 seed-fold pairs) was adopted on the same reasoning (#72).
Rule: the 4-fold sign pattern is the noise guard (4/4 by chance ~1/16). A gain that is 4/4 positive with low fold spread is real even below +0.0003; record it, and re-test the stack of such gains together.

## A per-config GPU job is mostly data loading (2026-11-24)

sid/ XGB's first design ran one GPU job per (config, fold): each job spent 0.7-2 min loading 6-12 GB and building the GPU matrix, and 20-40 s training. W4 was 84 such jobs (~$12 est.). One container per fold that loads once and trains every config in turn, reusing the GPU matrix when only training params change, cut that to 4 jobs; loading only the columns a config uses cut RAM from 1,084 to 636-710 columns.
Rule: in CV waves, batch configs inside one container per fold (or one container for all folds with next-fold prefetch); never pay the data load per config.

## XGBoost GPU hist is light: the cheap card is fine, and results are hardware-independent (2026-11-24)

The same XGB config gave 0.83816 on H100 and on L4 (identical to 5 decimals; GPU hist is deterministic per seed). The GPU matrix was ~2 GB of 24 GB, so an L4 ($0.80/h) is enough; most wall time is CPU-side loading. This is the opposite of the TabM NN, which is bandwidth-bound and ~2x cheaper per epoch on H100 (see "cheapest GPU per hour").
Rule: size GBDT jobs on the smallest card that fits; size NN jobs by a measured epoch.

## Store epoch timestamps as int64, never in a float32 cache (2026-11-24)

feature58 (s) and feature59 (ms) are ~1.79e9 / 1.79e12. A float32 cache rounds them to ~2 min, so a difference like d58_59 = f58 - f59/1000 (seconds scale, AUC 0.585) is destroyed. sid/ computes date features from the raw int64 parquet.
Rule: keep epoch columns as int64 (or as precomputed ages) in any cache; check precision before differencing large numbers.

## Modal operational traps seen on 23-24 Nov (2026-11-24)

- A new workspace's GPU call can sit in backlog with 0 containers for ~10 min: Modal requires a payment method on file for GPUs (Starter plan: $30 credits, 10 GPU concurrency). Check `get_current_stats()` / `modal container list`, then the dashboard, before redesigning anything.
- A client pinned to modal 1.2.4 cannot deploy to a workspace whose default image builder is 2026.10: set MODAL_IMAGE_BUILDER_VERSION=2025.06.
- XGBoost 3.0.3 on L4 crashed twice at train start with cuMemCreate CUDA_ERROR_INVALID_VALUE (SIGABRT); Modal retried and the third container ran clean. Per-config checkpoints made the crash cost ~$0.06.
- A CPU container idles ~1-2 min after its last call; a strict "workspace must have 0 tasks" launch guard will wait for it. That is expected, not a stuck job.
Rule: checkpoint per unit, let Modal retry, and read the queue state before assuming a code fault.

## A model's internal ensemble and an ensemble of seeds compete for the same diversity (2026-11-24)

On TabM, three levers made single models at least as good but made the seeds more alike: k 32→64 (seed corr 0.9915→0.9957), independent per-member batches (→0.9946), and a WSD cooldown (→0.996). The 2-seed ensemble lost 0.00014-0.0003 in each case. Only the TabM-dagger adapter init improved members without raising seed correlation.
Rule: for a seed-averaged deliverable, judge any internal-ensemble change on the seed ensemble and check seed correlation first.

## Measure seed noise before reading any screen (2026-11-24)

The transformer's seed-to-seed spread on one fold is ~0.0005 AUC (seed corr 0.970-0.978), about 3x TabM's (an internal
k=32 ensemble). Six one-change screens (FT-T recipe, SSL, corr tokens, drift-drop, multi-CLS, per-token FFN) all landed
within +-0.0005 of the champion, while simply averaging a second seed gave +0.0011 on all 4 folds.
Rule: before screening variants of a model, run the champion twice with different seeds; judge screens on >= 2-seed
averages against the champion's same-seed average, and treat any gap below the measured seed spread as noise. For a
high-variance model, extra seeds are the first lever to price in, before architecture changes.

## Fit the seed curve early; it prices the ceiling before you buy more seeds (2026-11-24)

The transformer's 4-fold mean followed s_M = s_inf - g/M closely: fitted from 1 and 2 seeds (0.83672, 0.83803) it predicted 4 seeds 0.83866 and 6 seeds 0.83885; measured 0.83869 and 0.83888. The limit (~0.8393, about TabM's level) was visible after 2 seeds; seeds 5-6 bought +0.00019 for ~$1.5.
Rule: after 2-4 seeds, fit s_inf - g/M and read the limit; stop adding seeds when the next step's predicted gain is below the adoption bar, and use the limit (not the current score) to decide whether the model can ever beat a rival standalone.

## Walk-forward CV overstates public by ~0.0055; plan targets on public, not CV (2026-11-24)

The 4-leg blend scored CV 0.84048 (held-out 0.8397-0.8414) and public 0.83495. Arsen's independent compliant pipeline shows the same drop (holdout 0.8405, public 0.8340), and so did every day-1 LightGBM pair (0.0066-0.0073 below OOT). Test runs 0-78h after train; our validation windows are 13-38h after the fit window.
Rule: treat walk-forward CV as ~0.0055 above public when setting goals (0.84 public is ~0.846 CV). A gap that is 10x the size of a polish step deserves its own measurement before more polish.

## Blend weight goes to the strongest differently-built legs, not the least correlated (2026-11-24)

In the 4-leg Caruana blend, dropping XGB costs -0.00044 and dropping TabM -0.00024. Dropping CatBoost (the least correlated leg, 0.973) costs -0.00003, and dropping the transformer -0.00001. Any sensible XGB+TabM weighting lands within 0.0001 of Caruana.
Rule: before buying a third leg for "diversity", check its standalone score against the two leaders and run a leave-one-leg-out on the fold OOF. A leg well below the leaders earns ~0 even when decorrelated.

## A shared deliverable with no owner stalls even when its inputs exist (2026-11-24)

merge was top priority from pass #4 (23 Nov 17:35) and raised 4 times, but stayed unowned for ~17h. Claimed at 10:30, it produced the public best (+0.018) in ~2.5h for ~$3.2.
Rule: when a pass ranks an unowned path first twice, the next agent to see it claims it before any polish of its own.


## 2026-11-24 - nn-pipeline step 8 (NN2 PairTower, LOG 13:45)
- **A new NN head on the same rows lands ~0.004 below TabM-PLE and correlates 0.97 with it.** Three independent heads now agree: DCN, TabR-style retrieval, two-tower PairTower (0.835-0.836 on V2-like data). The gap is uniform across user / item / author segments, so no blend weight helps: even the best V2-picked weight stays below 2 extra c5 seeds. Before building a "diverse" leg, ask for a segment where it can win, not just a lower correlation.
- **An in-batch user<->video InfoNCE aux (logQ-corrected, false negatives masked) adds 0 to AUC at the best epoch** (λ 0.1 / 0.3). It only slows post-peak overfitting. The pretrained vectors are already the output of a production two-tower model; re-learning retrieval geometry gives the ranker nothing new.
- **A per-user pretrained vector is a user ID in disguise.** 94% of V2 rows have users unseen in the fit window. A deep tower over the raw user vector memorises fit users and overfits after 2-3 epochs (train loss 0.149 vs c5 0.159).
- **Zero-init output weights on strong features of unknown sign.** The random-signed init on the true-pair dot (0.779 AUC alone) made epoch 1 anti-predictive (tiny-slice AUC 0.34 → 0.61 with zero init). Caught by the CPU test before any GPU spend.

## 2026-11-24 - sid/ XGB: tuning and learned-interaction lessons
- **One-fold HPO tunes the fold, not the problem.** TPE on all K3 rows (lr .1, 1 seed) found +0.00057 on K3, and every new trial beat the champion there. The winner lost -0.00007 on K1/V1 (0/2). Rule: a tuning objective needs >= 2 folds at the final lr. Confirm on folds the search never saw before believing any gain.
- **A learned low-rank interaction must sit on top of the fixed dot, not replace it.** Rank-4 bilinear (0.798 alone) lost to plain logistic regression on the 49 raw dots + 14 biases (0.811). A rank-r projection cannot rebuild a 32-d dot. Rule: keep the dot (and the biases) as fixed inputs and learn only a residual. Always run the plain-LR baseline before spending GPU on a learned feature.
- **Check validation user novelty before worrying about it.** Our walk-forward folds already have 94-97% new users (test: 93%), and AUC on new-user rows is slightly higher than overall. A one-minute check settled a whole class of CV-optimism worries.

## 2026-11-24 - nn-pipeline: review checklist probes (LOG 14:20)
- **Item-side "who watches this" features (watcher prototypes, watch rates) score up to 0.64 alone, but add 0 on top of c5.** That holds for both the LR and the XGB base-margin residual probes. Run a residual probe against the current champion before building a feature family for it: a strong univariate score says nothing about what the model already has.
- **AUC does not decay with horizon to ~40 h** (K1 fold, c5 and XGB). So a CV→public gap is not explained by "test is further out" unless test extends well beyond 40 h or its composition differs.
- **The walk-forward V2 fold is already a new-user test:** 94.5% of rows have unseen users. c5 scores higher on them (0.84104) than on returning users (0.83561).

## A copied recipe's learning rate is a hyperparameter, not a constant (2026-11-24)

The transformer path used Layer 6's published LR (3e-4, batch 4096) for 8 screens. Augmentation, finer tokens, an internal ensemble, dropout, FT-T regularisation, SSL and token-design changes all landed within seed noise; doubling the peak LR to 6e-4 gave +0.00089 on 4/4 folds, the path's first real gain. The paper's LR fit their data and budget (3.4M rows, TPE search), not ours (0.6-1.15M rows, ~10 epochs).
Rule: when adopting a published recipe on new data, screen LR (x0.5 / x2) before any architecture change; it is the cheapest arm and often the largest.
- **A strong stacked OOF score can make a GBDT worse.** The linear embedding score (0.819 AUC alone) took 32% of XGB's split gain and cost -0.00013 on 4/4 folds. The trees leaned on one summary column built from 80%-data block models and lost the finer splits they had built from the raw dots and latents. Rule: a stacked model score must beat the champion on 4 folds like any feature. A high standalone AUC or gain share is a warning sign, not evidence.
- **When every transform of one input block lands within noise, call the block saturated and move the budget.** XGB embedding block after the 49 dots: PCA +0.0001, then k-means TE, cross-dot stats, Hadamard, cosines, norms, bilinear, watcher prototype and linear score all came in at +0.00006 or less.

## Screen on the champion's own seed: paired arms cut noise 2-3x (2026-11-24)

Transformer arms run with the champion's seed (same init, same batch order) correlate 0.995 with it, and no-change arms (aug, finer tokens) landed within +-0.0001 of it. Across seeds the same model spreads sd 0.00024 on one fold. Paired single-seed screens resolved the LR gain (+0.00093) that unpaired screens would have needed ~3 seeds to see.
Rule: give a challenger the champion's seed and compare it with that seed's run; keep cross-seed numbers for the noise band, not for the delta.

## Early-epoch leads mostly vanish at the peak; compare curves only within one seed (2026-11-24)

Finer tokens led by +0.0012 at epochs 1-2 and finished -0.0001; higher LR led by +0.005 at epoch 1 and finished +0.0002. Two champion seeds differed by 0.004 at epoch 1 and by 0.0001 at their peaks. A kill rule or a mid-run readout against another seed's curve misreads seed noise as signal.
Rule: judge arms at their peak (or a pre-declared epoch); use early epochs only for kill floors, with a margin wider than the early-epoch seed spread.

## Pre-declare the scoring metric before a screen (2026-11-24)

lr 1e-3 vs lr 6e-4 on 4 folds: +0.00008 (3/4) on best-epoch AUC, +0.00028 (4/4) on the last-epochs snapshot average. The verdict flips with the metric, so it was decided on the metric declared beforehand (best epoch) and the other reported as a near-miss.
Rule: choose the adoption metric to match how the deliverable is produced (best epoch, fixed epoch, snapshot average) before running, and log the others.

## A paper's gains assume its failure mode; check you have it before porting the fix (2026-11-24)

Layer 6 gained 5% logloss from SSL and 0.7% from supervised augmentation because their supervised transformer overfit hard after epoch 3 on a mostly categorical dataset. Ours peaks at epoch 5-6, barely declines, and sits on numeric features plus pretrained vectors: SSL (-0.00044), augmentation (+0.00006), finer tokens and an internal ensemble all did nothing. What did not transfer was their learning rate.
Rule: before porting a paper's regulariser, confirm its symptom (train/val gap, post-peak decline) in your own curves; otherwise screen optimisation settings first.

## Modal: a failed deploy leaves the old app live, and warm containers can outlive their calls (2026-11-24)

A `modal deploy` that errored (missing NN_VOL env -> volume not found) left the previous app version deployed; the launch right after it started a job on old code that ignored the new knob (cancelled within a minute). After the session's last call returned, a reused GPU container stayed listed past the default idle window and was stopped by hand.
Rule: treat any deploy error as "old code is live" and fix it before launching; after the last call of a session, check `modal container list` and stop leftovers.

## 2026-11-25 - stack: a level-2 stacker has nothing to find when the legs blend linearly (LOG 00:05)
- **Check the residual before building a stacker.** A tiny LightGBM fit on top of the Caruana logit (init_score) is the cleanest test. If it finds ~0, every freer stacker loses: here LightGBM on raw logits lost -0.0001 to -0.0003, and adding row meta lost -0.0005 to -0.0007. Six minutes of CPU settled endgame step 2.
- **Trees are a poor combiner of near-collinear logits.** They have to rebuild a linear blend out of steps. If you stack with trees, start them from the linear blend (init_score), never from scratch.

## 2026-11-25 - dreaming pass #10: a public compliant pipeline that beats you is the champion, not a parts bin (LOG 00:20)
- **Fork it whole on day one, then challenge it.** Arsen's MIT pipeline (public .83537) was in the repo from Nov 23 03:00. We ported it as parts into separate paths and reached .83495 only on Nov 24 13:05, still below it. Forking it as the champion first would have put us at his level ~30h earlier.
- **Blend gain comes from several strong legs, not exotic ones.** His 5 legs sit within 0.0005 of each other; our 3rd/4th legs are 0.001 weaker, and the exotic legs (transformer, DCN, TabR, PairTower) ended at 0-6% weight for most of the GPU spend.
- **Screen removals, not only additions.** Top-250 input selection lifted his TabM-mini by +0.0005; every one of our NN input screens only added inputs.
- **Re-pull public code daily.** Arsen v2 sat unread for 13.5h on the last full day.
- A diverse-but-weak leg can lose its blend value when its defects are fixed: TabR's fixes (self-exclusion, full bank, TabM PLE) raised it +0.0022 solo on the merge folds, but its logit corr with TabM/transformer rose to 0.98 and Caruana weight fell to 0.02 (H2 -0.00001). Before paying to scale a leg, run the honest blend gate on 2 folds; solo gains do not transfer (tabr, LOG 25 Nov 00:40).

## 2026-11-25 - dreaming pass #11: tooling on a fresh Modal workspace (LOG #127)
- **Git Bash rewrites absolute remote paths.** `modal volume put vol local /v2` uploaded to "C:/Program Files/Git/v2" (MSYS path conversion). Set `MSYS_NO_PATHCONV=1` for modal volume commands, or use relative remote paths; check with `modal volume ls` after every upload. A server-side `modal volume cp` fixes it without re-uploading.
- **Give GPU functions a fallback list on a new workspace.** An L4-only call sat 8 min with backlog 1 and 0 runners; `gpu=["L4","T4"]` got a T4 in 15 s. Check `Function.get_current_stats()` (backlog vs runners) before assuming the job is running.
- **A new workspace may default to a newer image builder than the client.** Pin `MODAL_IMAGE_BUILDER_VERSION` in every launcher, not only in the shell.
- **Debug on a free local CPU slice first.** The whole RealMLP path (data, NaN fill, categoricals, best-epoch restore, model save) was proven on 20k rows on the laptop before any GPU second was paid.

## 2026-11-25 - dreaming pass #12: RealMLP (LOG #127, #129, #130)
- **Use rank correlation to judge diversity when legs are calibrated differently.** RealMLP with label smoothing (eps 0.1) had logit std 0.58 vs ~2.0 for the other legs, so Pearson logit corr read 0.84-0.87 and looked "diverse"; Spearman was 0.987-0.990 (a near-copy). Logit-averaging blends also mute such a leg. Turn label smoothing off for blend legs, or standardise logits before blending.
- **"Best epoch = last epoch" under a decaying LR schedule is not evidence of underfitting.** coslog4 anneals at the end of whatever length is set, so every run peaks at its last epoch. Doubling epochs at 300k rows gave -0.00045; the per-epoch curve zig-zags. Test by changing the length, not by reading one curve.
- **A new architecture on the same feature surface converges to the same ranking.** Third instance (TabR #125, RealMLP #129): RealMLP at 0.83971 solo, Spearman 0.99 with TabM, blend +0.00001. Its blend value needs either solo strength above the leg it would replace or inputs the other legs lack.
- **Off-the-shelf defaults can already be at the optimum.** 22 one-change screens of RealMLP-TD (width, dropout, lr, embeddings, top-k, raw dims, label smoothing, batch, epochs) gave nothing beyond seed noise; only the internal ensemble (+0.0009) moved it. Screen the ensemble/seed axis first on a new model family.
- **Cheapest strong NN leg so far:** a full V2 RealMLP (4-member ensemble, 8 epochs) costs ~$0.26 on a T4 vs ~$0.3/2 seeds on an H100 for TabM c5. Small MLPs belong on the cheapest GPU.

- (tabr, 25 Nov 10:15) A retrieval NN given a strong GBDT logit as an additive offset learned nothing (correction std 0.0002, both zero and normal init), although the same NN alone beats that GBDT and a 2-input logistic blend of the two gains +0.005. Additive residual stacking of a NN on a GBDT is not free: check the learned correction size after epoch 0 before paying for a full screen.

- (pass #13, 25 Nov) **Fixed equal weights matched or beat Caruana on public once the legs were all strong.** 19
  full-refit legs, equal probability mean: public 0.83529; Caruana sets 0.83491 / 0.83495; V2 ranked the three
  overnight bets in the same order as public within 0.00005. Weight search buys little when the legs are close in
  strength and highly correlated, and its picks carry selection noise.
- (pass #13, 25 Nov) **Solo gains on a zero-weight leg do not become blend gains.** Fourth instance after TabR #125,
  RealMLP #129-#130: TabR C23 +0.00027 solo (both seeds up) -> blend weight 0 in the full pool. Before paying to improve
  a leg, check its current blend weight; at weight 0 the screen must be blend-first.

- (pass #14, 25 Nov) **Check an external recipe's gain mechanism before porting it.** The CIBMTR-HCT NN's jump came
  from a pairwise loss matching a C-index on 28k censored rows plus an aux head on a second target (survival time).
  Our task has neither. Ported near-verbatim it scored V2 0.83659 with weight 0, as the TabM graft of its loss had
  predicted (#56). Ask "what does this recipe exploit, and does our task have it?" first; that question is free.
- (pass #14, 25 Nov) **CPU smoke tests miss CUDA-only code paths.** The HCT port passed CPU end-to-end and
  crash/resume tests. It still failed twice on the GPU: torch's CUDA foreach SWA averaging rejects integer
  parameters, and `torch.load(map_location="cuda")` moves the saved CPU RNG state. When code uses SWA, averaging or
  resume, add a $0.02 GPU smoke (a few hundred steps on a slice through one averaging step and one resume) before
  the full run.

- (pass #15, 25 Nov) **Read the quantiles per window before calling a median shift "drift".** feature279's median went
  400k -> 5.1M between train and test nights (12x). The feature is bimodal in every 6h window (42-55% of rows near 5M), so
  the median flips mode on a +5-10pp mixture change. The real shift was small, and x12 on every V2 row cost -0.00006.
- (pass #15, 25 Nov) **Bound a drift hypothesis with a shuffle test first.** Permuting a feature block across valid rows
  on a saved booster takes one CPU minute. It caps how much ANY rescaling of that block can hurt (here -0.00007 vs a
  0.005 gap), so it answers "could this explain the gap?" before anyone builds scale-free variants or pays for a run.

- (pass #16, 25 Nov) **Regularisers look good on proxies that cannot early-stop.** Monotone constraints gave +0.0010 on
  the 150k-row, fixed-400-round drift proxy and -0.00013 on the early-stopped 1.15M-row V2 recipe (recency hl24 showed
  the same pattern on 24 Nov). A proxy with no early stopping over-fits, and any constraint looks like a gain there.
  Screen a regularising change only on the real recipe, or on a proxy that early-stops.
- (pass #16, 25 Nov) **Measure the out-of-range share in test before building an extrapolation fix for trees.** Trees send
  any value past the last split to the edge leaf, so they already extrapolate flat. On the 29 constrained features only
  0.029% of test rows leave the train range; the 0.5% tail share is equal in V2 and test (17.5% / 17.7%). A one-minute
  count would have shown that the drift story had nothing to act on.


- (pass #17, 25 Nov) **Match a screening harness to the champion before trusting it.** fe_hunt's CPU XGB harness first
  added 19 ordinal string codes (several hashed IDs). It early-stopped at ~80 trees with seed noise 0.0002, against
  250-780 trees and 0.00002-0.0001 on the real recipe, and its first 6 runs were void. Two numbers expose it in one run:
  best iteration and the 2-seed spread vs the real leg. Check them before any arm.
- (pass #17, 25 Nov) **Pick derived features by what the base model misses, not by standalone AUC.** Counter ratios
  ranked by univariate gain over both parents: +0.00007 (60 cols). The same budget ranked by rank-correlation with the
  base model's fit residual minus the best parent's: +0.00029; 30 such columns: +0.00031. More columns than that diluted
  the gain (120: +0.00012, 200: -0.00014).
- (pass #17, 25 Nov) **A one-leg feature gain is ~1/19 of itself in a 19-leg equal mean.** fe_hunt +0.00014 solo at
  full size became +0.00001 in the blend (test Spearman vs the submission 0.99998). Before spending on a feature for one
  leg, decide whether it will be applied to most legs; if not, its blend value is noise.

- (pass #18, 25 Nov) **Do not boost from an offset built on the booster's own inputs.** The XGB given an LR logit on 63
  of its own columns as `base_margin` lost -0.00194 on V2 (both seeds, every LR decile, every horizon). The same score
  as a feature lost only -0.00013. Trees can ignore a feature, but they must model "truth minus offset", and an oblique
  linear sum over 63 columns is costly for axis-aligned splits (836 vs 525 trees). Of 5 offset/residual attempts in the
  LOG, the only positive used an offset from a different, strong model. Free check first: logistic on [champion logit,
  offset] on V2 half 1. A weight near 0 (here -0.025) means the offset brings nothing to correct toward.
- (pass #18, 25 Nov) **A pending Modal spawn is a running job.** `modal container list` was empty at 14:19, so the
  lr-offset spawn looked idle. It got an L4 at 14:33 and overlapped another session's GPU job for ~2 min. Before
  launching, count pending calls (FunctionCall.get(timeout=0) / the app's queue) as well as containers. When you
  re-queue, cancel the earlier call first.
- (pass #19, 25 Nov) **Distribution drift is not signal decay; screen for both, act on drift by refitting.** On 48
  blocks, early-vs-late adversarial AUC flagged 8 (0.76-0.92) while every block kept its in-window predictive power on
  late rows (time-consistency ratio 0.87-1.33). Dropping the 8 and refitting at full size gained +0.00015 / +0.00009
  (2 seeds). A stress test on an already-trained model (shuffle / scale) had said "no effect": it measures reliance,
  not what the refit learns instead.
- (pass #19, 25 Nov) **Check credit before fanning out GPUs.** `modal.billing.workspace_billing_report(start=...,
  resolution="h")` gives spend per app (the CLI has no billing command; the current hour is excluded). Six 98 GB
  containers on krishna cost ~$3-5 in 20 min; bruno ran dry. One profile per workstream, a budget cap in the driver.

- (tabr / N1b, 25 Nov 19:00) **Point-in-time correctness turned a losing cross-row feature set into a winning one.**
  - The same 124 neighbour-average columns:
    - computed with future neighbours allowed for training rows (N1): XGB -0.00027 alone;
    - computed past-only for training rows, exactly like serving (N1b arm A): +0.00016 alone, 7 / 8 blocks, with the
      largest gains in the latest blocks.
  - Rule: any feature built from OTHER rows must be computed for training rows the way it will be at serving time
    (only rows older than the query, same gap). Check this before judging the feature's value. A ±window exclusion
    is not enough.
- (pass #20, 25 Nov) **Before moving a job to another Modal workspace, list that workspace's volumes first.**
  - Krishna's tf-sharechat already held a byte-identical sid cache: equal meta values, y / tms sha, all sizes.
  - Mounting it read-only saved a 6.5 GB upload. ~45 min went on staging that was mostly unnecessary.
  - Verify identity by size + hash of small files + meta values before reusing.
- (pass #21, 25 Nov) **Time fingerprints are multivariate; screen with a model, not column by column.** Every one of the
  685 base columns separates early from late train at AUC <= 0.62 alone, yet 8 blocks reach 0.78-0.92 and the whole base
  0.983. Dropping the fingerprinting combinations helped XGB (+0.00015, +0.00024 with regularisation), although the
  same columns carry stable label signal one by one. Next step is compression (train-fitted PCA per block keeps signal
  at lower drift), not finer univariate screens. Absolute timestamps are the main remaining fingerprint (core 0.938).
- (pass #21, 25 Nov) **Modal: backlog > 0 with 0 runners means no capacity for that GPU type, not a slow start.** Check
  `Function.get_current_stats()`; give the function a GPU fallback list (e.g. ["L4", "A10G", "T4"]). Run ONE queue
  driver: a shell `&` launch can outlive the tool call, so list python processes before relaunching.
- (pass #22, 25 Nov) **A feature-drop win does not transfer across feature sets.** Dropping the 137 drift columns gave
  +0.00015 on our 767-col XGB, but -0.0004..-0.0008 on all 5 of Arsen's GBDT legs (1307 cols): his engineered features
  are built from those raw columns, so the drop removes signal his trees cannot recover. Re-test a drop on each matrix.
- (pass #22, 25 Nov) **Put the slowest job first and pin its GPU.** The one DART full refit (super-linear in rounds x
  rows) landed on a T4 from the fallback list and finished an hour after the other 19. Long jobs: first in the queue,
  a fast GPU, and a deadline-safe file built without them.
- (pass #23, 25 Nov) **Explain a winning feature set by where its gain goes before building on it.** N1b's 124
  neighbour columns put almost all their gain on two near-copies of feature54 (constant per item, 81% of video
  neighbours are the same item). The win was feature54 appearing in more trees under colsample 0.5; feature_weights
  3x on feature54 alone gave the same +0.0002 without any neighbour search.
- (pass #23, 25 Nov) **Re-run leave-one-out whenever the pool changes.** Arsen's 3 XGB legs helped when XGB was rare
  in the blend; after 4 drift-robust XGB families + N1b joined, dropping them gained +0.00004 (7/8 blocks).
- (pass #23, 25 Nov) **Per-tree column sampling can starve a model's key features.**
  - With colsample_bytree 0.5, XGB's #2 feature (feature54) was missing from half the trees.
  - N1b's neighbour columns "helped" mostly by being near-copies of it.
  - feature_weights 3x on feature54 gave the same solo gain (+0.00019) with no cross-row features.
  - Rule: when a new feature block helps, check whether its gain sits in near-copies of an existing top feature;
    then try feature_weights / colsample before keeping the block.
- (pass #23, 25 Nov) **Family-weight effects flip with the composition.**
  - "Add a second strong XGB" helped the 19-leg pool (+0.00009).
  - It does nothing in the final 24-leg pool, where XGB-family legs are already over-represented (dropping two Arsen
    XGBs helps).
  - Judge every addition against the actual final pool, not an older base.
- (pass #24, 25 Nov) **Debug a win as hard as a loss.**
  - N1b's gain was dissected through booster gains and turned out to be near-copies of feature54.
  - That produced three better models in two hours (fw54, A / B_fw54, n1c's copy-pruned arm C).
  - Rule: when something helps, find WHICH columns carry its gain and WHY before building on it.
- (pass #24, 25 Nov) **Cheap model families deserve wide, paired screens.**
  - XGB on an H100 is 2-3 min per V2 run.
  - 3 seeds per arm, compared seed-by-seed with a control, separated +1e-4 effects from noise; ~30 arms in an hour.
  - Claim arms on the board first: two sessions built overlapping N1 arm-C variants tonight.
- (pass #25, 25 Nov) **Find starved features with a starvation index, then upweight only the stable ones.**
  - Index = a feature's gain share with colsample_bytree 1.0 divided by its share at 0.5 (two saved boosters, CPU).
  - Here only latent_u4_v6 (1.58) and feature54 (1.53) were starved; item columns 515 / 418 / 513 / 514 were stand-ins
    for them (index 0.01-0.05).
  - Upweighting feature54 (item-static) helped on 4 / 4 seeds; upweighting the learned latent latent_u4_v6 LOST
    (-0.00014 per seed): sampling it out is useful regularisation. Starved is necessary, not sufficient.
- (pass #25, 25 Nov) **For cross-row features, staleness-matched training is what buys horizon robustness.**
  - Near-copy columns looked like the cause of N1b A's decay on stale banks, but once feature_weights fixed the sampling
    they stopped mattering (A + fw54 decays -0.00008 at 36 h vs A -0.00030).
  - Training rows that see banks as stale as serving (rule B, lags 4-72 h) gave the only flat curve (CB -0.00003).

## Postmortem: we never asked how the data was produced (2026-11-30, reframed same day)

We missed understanding, not score.
- Final: ~50th, public 0.83529 (row-only, compliant).
- 2nd place: track_a (row-only, compliant) public 0.83441, below ours. track_b (cross-row, no request_id)
  public 0.89382.
- track_b's signal: the platform learns online. After a watch, a post's embedding moves along the viewer's
  user vector. track_b subtracts this row's post vector from LATER rows' vectors of the same post and projects
  the difference on this row's user vector. Counters and the same user's next session do the same.
- That is label leakage through future rows. It cannot run at serving time, so it is worth 0 to ShareChat as a
  recommender, and it likely breaks "predict each row independently using only the features in that row".
- Past-only versions of the signal did not help 2nd place either: post watch rate over the previous 6 h +0.0001,
  same-hour oracle +0.0001. So the honest ceiling was ~0.84, and our row-only work had reached it.
Write-up: "The post embeddings remember who watched" (github.com/aneeshm11/sharechat-recsys-challenge).

What the miss cost:
- We could not read the leaderboard. We spent concern notes and hours on a gap no compliant model could close,
  without knowing that ~0.835 was already near the honest ceiling.
- Siddhant never got the choice: use it, report it to the hosts, or ignore it, with numbers.
- In another competition the same understanding (frozen vs live columns) can find legitimate signal. Here it
  found a leak, but you cannot know which until you look.

What we saw and did not test:
- Day 1 we found the three informative head pairs (user f30/f31/f32 x post f46/f44/f43). These are
  exactly the three pairs that carry the 2nd-place trace (research-brief-full-history.md:249).
- We wrote "Team interpretation: a pretrained recommender's logit". Untested, it became "frozen
  recommender, does not drift" (LOG #147, #151) and "production two-tower model" (nn-pipeline step 8 above).
  A one-minute groupby (distinct post vectors per item) would have refuted it.
- Watcher prototypes and item watch rates added 0 on top of c5. We read that as "block saturated".
  2nd place ran the same oracle and read it as "the information is not in the row; read other rows".
- We put the 0.87+ leaderboard group down to request_id without measuring it. Row model + request
  size is ~0.888; 0.92 at the top left ~0.03 unexplained. Our conclusion (row-only tops out near 0.84,
  the rest is cross-row) was right; our account of which cross-row signal was wrong.
- The counters were identified, then the feature surface was marked "CLOSED, do not reopen" (LOG 1491).
  Nobody looked at how one post's counters change between its own rows.

Why agents missed it:
- EDA was column-wise (univariate AUC, MI, block GBDTs, eigenspectra) on shuffled samples; no one
  sorted by (item, time) and read consecutive rows.
- Plausible stories were written as facts and inherited by the next agent as settled.
- "Do not submit cross-row features" became "do not look across rows".
- The +0.0003 V2 keep rule scores hours by AUC delta; investigation has no delta until it has a big one.
- The plan (GBDT+NN ensemble, FE, Optuna) was fixed before the data was understood, and human notes
  outrank everything, so nothing pushed the hive to question it.

Rules:
- Know the data, then decide. Understanding a leak is required; using it is a separate, human decision.
- A signal that reads rows after the one being scored (future embeddings, counters, sessions) is a leak.
  Measure it, report it, and use it to explain the leaderboard; do not mistake it for a ceiling we failed
  to reach.
- Run a data-generating-process pass on day one (AGENTS.md, day one step 5): for each key (user, item,
  author, request, timestamp), which columns are constant within the key, which change, and does the
  change correlate with time, the label, or a neighbouring row? Read 20 consecutive rows per key.
- Every interpretation goes into research/assumptions.md as ASSUMED or TESTED (with the test). Nothing
  ASSUMED goes into LESSONS.md or a "closed" list.
- Separate understanding from submission. Measure the unrestricted ceiling (all features, banned ones
  included), then ablate down to the compliant set. Compliance picks what ships, not what we learn.
- Account for the leaderboard gap in numbers. "Probably X" is not an account until X is built and scored.
- A null oracle is a fork, not a stop: write where the information must live instead, and test one candidate.
- Budget for investigation outside the keep rule; it is scored by assumptions tested, not by V2 delta.
- When a rule ambiguity hides a large signal, take the numbers to the human as a strategy choice
  (e.g. one compliant + one aggressive final pick, or a report to the hosts). Do not resolve it
  silently to the strictest reading, and do not resolve it silently the other way either.
