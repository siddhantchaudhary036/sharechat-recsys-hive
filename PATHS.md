# Paths

The parallel directions currently being evaluated. The work itself lives in
`work/<path-slug>/`; this file is the frontier view.

| Path | Hypothesis | Best so far | Next step | Who | Status |
|------|------------|-------------|-----------|-----|--------|
| gbdt-baseline | LightGBM on row-local features with safe categorical handling gives a strong, prize-eligible AUC fast | public 0.81604 (v1, ref 58759536); blend v1+local1 public 0.81647 (ref 58760770, current public best); OOT 0.82331 | none - superseded (pass #4): LightGBM with native ID categoricals early-stops at 38-69 trees; XGB on the same F1 features is +0.0104 CV (LOG 13:35) | Muse (kaggle-line + grind cron) | dead |
| cv-pipeline | A shared K-fold CV harness lets the hive judge feature/model changes without burning the 5/day submission quota | harness built + replicated Kaggle vs Modal to 5 decimals; best FE config FE_F1R_nv CV 0.82077 (5-block folds) | none - job done (pass #4). Its 9 FE verdicts (0.82033-0.82077) were measured on the capped LightGBM, so they are not saturation evidence; the harness stays in work/cv/ as a tool | Muse (cv agent) | dead |
| nn-embeddings | A neural-net leg adds ensemble diversity the GBDT family cannot provide on its own | OOT 0.82738 (NN v1); OOT 0.82419 (NN v2); GBDT+NN v1 blend public 0.80820 (regression) | none - superseded by nn-pipeline (pass #4) | Muse (nn agent) | dead |
| lenovo-local | A diverse local run on the Lenovo gives blend material independent of the Kaggle line | OOT 0.82278 (local1); in blend ref 58760770 (public 0.81647) | none - its blend partner line (gbdt-baseline) is dead (pass #4) | Muse (lenovo-line) | dead |
| catboost-categoricals | CatBoost native categorical handling of high-cardinality user/post IDs beats manual encoding | none - 0 successful runs (cat_f1_a failed on dtype; fix committed, unverified) | brief issued to agent2 2026-11-23 12:22; no claim post or output since -> claim treated as stale (pass #4). Low priority; enters the blend only on the merge fold contract | unclaimed | dead (pass #5) |
| gbdt-zoo | A matrix of GBDT classes x feature views x params, pooled and greedily blended on OOF, beats any single GBDT | xgb_f1_a CV 0.83085 +/- 0.00241 (5-block harness folds); blend lgb_f1_a+lgb_f2_a OOF 0.82113 (submission_blend_top2.csv held) | STARVED (pass #4): further batches on the 5-block harness folds cannot merge with the walk-forward legs; a zoo leg re-enters only if re-emitted on the merge fold contract | Muse (zoo line) | dead (pass #5) |
| nn-pipeline | A ground-up TabM-style NN on row-local features (PLE numerics, correct-pair embedding interactions, no ID tables); scope = the NN itself (aux losses, training tricks, encodings), delivering fold OOFs + FULL test preds (Siddhant 21:40) | champion **c5** = c4 + TabM-dagger adapter init: reproducible 4-fold mean 0.83949 vs c4 0.83923 (fixed E4, 2 seeds; +0.00025, 4/4 folds, 8/8 pairs); c4 oracle 4-fold 0.83936 (LOG #43); full-train test e3/e4 verified (#46). Discarded: W4 inputs 6/6, config bags (#51), c4_hct V2 -0.00081 (#56), WSD cooldown (better seeds, worse 2-seed ensemble, #58); c5 holds at M=4 (V2 0.84076, #76); independent member batches and k64 rejected (#79); FULL refit stopped by Siddhant (#84); NN2 PairTower (two towers + learned pair scores + InfoNCE aux) solo 0.83643 V2 (-0.0039 vs c5(2)), corr 0.973, best blend 0.84001 < c5(4) 0.84076 at every arm/epoch: closed (LOG 13:45) | GPU paused after step-8 dream pass (pass #8: same-architecture polish starved until the CV->public gap has a read); c5 fold OOFs + V2 weights saved; next swing is Siddhant's call | Claude Code (Modal modal-acct-k H100 - L4 measured 6.6x slower, Siddhant-approved 24 Nov; Kaggle T4 queued 70+ min x2) - work/nn-pipeline/ | promising |
| transformer | A Layer-6-style tokenized Transformer (14 embedding-vector tokens + binned numeric-group tokens + categorical tokens), trained jointly with a contrastive self-supervised loss on train rows, learns interactions differently from TabM's MLP and adds blend gain over TabM + XGB on the same folds | champion **sup_lr6** (tf_sup + peak LR 6e-4): single-seed 4-fold **0.83760** (K1 0.83634 / V1 0.83680 / K3 0.83865 / V2 0.83862), +0.00089 4/4 over tf_sup seed 0. Merge leg in use: tf_sup 6-seed 0.83888 (lr 3e-4; full fit + saved weights). Not adopted (13 arms, LOG 13:55-16:00): FT-T recipe, SSL, corr24, nodrift, 8 CLS heads, per-token FFN, dropout 0.2, TabM-mini token adapters (4x cost = 1 seed), supervised aug, 8 cols/token, no-crosses (-0.013), 6-epoch cosine, lr 1e-3 (+0.00008 3/4; snapshot +0.00028 4/4 near-miss) | GPU stopped by Siddhant 16:05 (~$13 of $15). Open item for merge-2: sup_lr6 has single-seed fold OOF only; a seed bag + full fit needs Siddhant's OK | Claude Code (Siddhant's PC -> Modal modal-acct-k) - work/transformer/ | starved (pass #9) |
| merge | One fold contract plus probability/logit averaging of OOF-verified legs gives a blend that beats the best single leg on >=3 of 4 folds AND on public | **public 0.83495** (submission_c9504da4, 24 Nov 13:05, new public best; CV 0.84048, gap -0.0055): Caruana logit blend xgb .50 / TabM c5 .31 / CatBoost .14 / transformer .06 of FULL-train refits (all models saved); held-out gain +0.00038..+0.00047 over XGB; leave-one-leg-out XGB -0.00044, TabM -0.00024, CB -0.00003, tf -0.00001 | pipeline in place (work/merge/caruana.py, make_sub.py): re-blend + rebuild in minutes when a leg changes; re-run Caruana with DCN when Muse's blend path lands its 4-fold OOF; final 2 picks with Siddhant | Claude Code (Siddhant's PC; GPU fits on Modal modal-acct-b + modal-acct-k, Siddhant-requested 24 Nov 10:20) - work/merge/ | promising |
| retrieval | A retrieval model over train-only neighbours (TabR / ModernNCA style) adds a non-parametric view with low rank correlation to the parametric legs | sandbox protocol (first-N rows, fit 80% / valid 20% - NOT the merge fold contract): champion warm0 TabR 150k seeds 0.8256/0.8259 (mean 0.8258); 60k 0.8136; sid-recipe XGB on the same 150k split 0.8333 solo, best NN+XGB blend 0.8353 | none - path COMPLETE at it30 (2026-11-24 07:30 IST, Siddhant's iteration mandate). Sandbox-only: never produced merge-contract fold OOF, so not in the merge pool. Full log + lessons: work/retrieval/ | Muse (main chat; CPU on HP laptop + VM) | dead (complete) |
| tabr | Fixing the merge-2 TabR leg's defects raises solo AUC and blend value; reopened 25 Nov 02:40 with 4 ideas (XGB-residual, past-only context, CF contexts, top-feature key) | V2 2-seed: tabr2 0.83932; reopen best C23 (past-only context + gap emb + user/video CF contexts) **0.83959** (+0.00027). Blend: base4+C23 +0.000007 (w 0.04), full pool +0 (w 0). XGB-residual collapses to the offset (0.83571); top-feature key -0.00011 | none - closed again (LOG 10:15 25 Nov): solo gains do not buy blend weight. tabr2 test csv stays in merge; C23 V2 preds in out/registry/tabr_c23 | Claude Code (Siddhant's PC CPU; GPU modal-acct-b) | dead |
| dcn | A real DCN-v2 cross network over TabM c5's field embeddings (PLE, cats, raw-embedding projections), zero-init residual, stacked before or parallel to c5's BatchEnsemble tower ("DCN-T"), beats c5 and can replace it as the NN leg. The old dcn/dcn2 legs were deep-only 2x128 MLPs sized at 60k rows | old leg dcn2 0.83572 (#119); reference c5 fixed E4 M=2 0.83949 (V2 0.84034, paired noise ±0.00012) | plan work/dcn/PLAN.md: CPU fork of nn_modal + bit-identity test, then V2 pulse X1 stacked / X2 parallel (G1 ≥ +0.00012) -> knobs (GDCN gate, Tri-BCE) -> 4-fold (G2) -> Caruana (G3). PARKED by Siddhant 2026-11-25 00:10 ("stop here"), nothing run, $0 spent | Claude Code (Siddhant's PC; Modal modal-acct-k H100, one task at a time) - work/dcn/ | parked |
| stack | A shallow monotone level-2 model on the leg logits (per-leg transforms + a few stable row meta-features) beats the linear Caruana logit blend on honest later-time holdouts | NOTHING beats Caruana (LOG 00:05): residual-on-Caruana +0.00000/+0.00001/+0.00000 (H1/H2/H3); LR ties; splines -0.0001; LightGBM on logits -0.0002..-0.0003; + meta -0.0005..-0.0007 | none - closed. Blend is capped by the legs, not the combiner | Claude Code (Siddhant's PC, CPU only) - work/stack/ | dead |
| drift | The -0.0055 CV->public gap comes from the test period itself: test sits 0-78h after train end (median 40h) while CV valid covers 0-38h (K1) / 0-13h (V2) | LOG 2026-11-24 23:30: matched-clock AV train-vs-test 0.965/0.963/0.968 at 24/48/72h = train-vs-train 0.966/0.970 (no test-specific shift); counters cycle day/night, do not trend (ratios skipped); horizon decay flat to 36h, -0.0022 at 48-60h (~0.0005-0.0015 of the gap); recency hl24 proxy +0.00056 3/4 but FAR fold -0.00014 and ES-noisy, not adopted; counter stress (LOG 25 Nov 13:55): feature255-286 x12 on V2 -0.00006, x100 -0.00008, block shuffled -0.00007 (saved 6c981dcf V2 booster); the 5.1M-vs-400k median gap is a bimodal mixture flip (upper mode 42-55% in every window), not a 12x scale change; counters ruled out, no scale-free drift-hedge pick | none on CPU. Optional: sid champion with half_life_h=24 (GPU, Siddhant's call) | Claude Code (Siddhant's PC, CPU only) - work/drift/ | done (gap not fixable by drift correction) |
| arsen-port | Arsen v2's 5 compliant models (XGB d3, LGB ordinal, TabM-mini rich/raw/top250; public .83507, blend .84162 on his K3-like split) add strong, partly different legs to our blend | none yet | his code unchanged on V2 (cutoff = row 1.15M) + his full refits -> blend on V2 halves with our 4 legs -> submission for Siddhant | Claude Code (Modal modal-acct-k, 1 GPU container) - work/arsen_port/ | exploring |
| realmlp | RealMLP (pytabkit RealMLP-TD: robust scale + smooth clip, PBLD numeric embeddings, diagonal front scale, NTK param, parametric act) on the XGB+pca 797-column surface is a strong NN leg that is not TabM | V2 r3 (+39 ID encodings) 0.83987, blend +0.00006 (w 0.05); r2 0.83988, blend +0.00003; FULL test preds for r2 in out/realmlp/test/realmlp_full.csv (in the 0.83529 public sub) | none (starved after 12:00, pass #13/#14); preds on file for merge | Claude Code - work/realmlp/ | done |
| hct-odst | the CIBMTR-HCT 11th-place NN (one ODST soft-tree layer + pairwise hinge + aux head + SWA), near-verbatim, adds a tree-like NN leg | V2 0.83659 (verbatim) / 0.83646 (BCE twin); Caruana weight 0 for both (LOG 2026-11-25 10:50) | none | Claude Code (Modal modal-acct-c) - work/hct_odst/ | dead |
| sid-lgb-legs | 3 LightGBM legs with different ID encodings (native cats / OOB counts / OOB TE) + their own params add blend gain over sid XGB + CatBoost | K3 100k-slice smoke only: A 0.8336, B 0.8361, C 0.8359 (no verdict). Expected +0.0001..+0.0003 | ON HOLD (Siddhant 23:55) behind the arsen-port GPU work; if resumed: V2 only | Claude Code (Modal modal-acct-b CPU) - sid/sid_lgb_modal.py, sid/lgb_lab.py | parked |
| dcnv2 | A DCN-v2-style model (low-rank cross network + parallel deep tower) on the standardised-numerics + engineered-crosses surface is a structurally different NN leg from TabM and the retrieval MLP | sandbox 150k mean 0.8257 (2 seeds, it11 config) - dead tie with the retrieval champion (0.8258); 60k champion 0.8155 (it17, deep-only hidden 128). Cross branch worth ~0 (deep-only won); engineered crosses worth +0.0154 (it20 ablation) | none - path COMPLETE at it20 (2026-11-24 11:50 IST, Phase-2 directive). Its champion is the DCN leg of the blend path. Lessons: work/dcnv2/ | Muse (main chat; CPU on HP laptop + VM) | dead (complete) |
| blend | The DCN champion, retrained per walk-forward fold, blends with nn-pipeline's c5 TabM (fixed delivered OOFs) above c5 solo on the merge fold contract | V2 screen only so far: DCN solo 0.83536 (seed 0) / 0.83586 (2-seed bag) vs c5 0.84034; Pearson corr 0.962-0.964; equal-weight logit blend NEGATIVE (-0.0007 / -0.0006); small weight w~0.15 gives +0.0002 (diagnostic only) | it3 in production on the HP: DCN seeds 0,1 on K1/V1/K3 for the first 4-fold verdict; then weight-transfer + decorrelation probes (crosses-off leg); 20 iterations total per Siddhant 2026-11-24 12:00 | Muse (main chat; training on HP laptop, CPU) | exploring |
| monotone-xgb | Monotone constraints on the clean dose-response features (latent sums, stable counters) make the sid XGB extrapolate better under drift: a leg that differs in how it handles drift, not only in seed | V2 0.84087 vs ctrl 0.84100 (-0.00013, both seeds down); blend w 0 (base4 + pool, add and swap); 48-60h proxy: constraint helps LESS far (+0.00061) than near (+0.00103); 0.029% of test rows out of train range (LOG #147) | none - one run, closed | Claude Code (Siddhant's PC; Modal bruno L4, ~$0.2) - work/monotone/ | dead |
| lr-offset | Boosting the sid XGB (1771ead8 V2 recipe) from the pretrained recommender's logit (LR on 49 user x video dots + 14 biases, 0.811) as base_margin lets the trees learn only a correction | V2 solo **0.83906 (-0.00194, both seeds)**; blend base4 +0.000033 (w .09), pool +0.000016 (w .02), swaps negative (LOG #151) | none - dead (pass #18): loses in every LR decile and horizon slice; LR logit adds 0 over the champion (stack weight -0.025) | Claude Code (bruno L4, ~$0.35) | dead |
| n1c | N1b's video-space neighbour means of item-static columns are copies; drop them and give the sampling boost directly (fw54) to separate sampling from real neighbour signal | V2 2-seed CA **0.84131**, CB **0.84128** (plain 0.84100, fw54 0.84119, A / B_fw54 0.84127); CB flat on 36 h stale banks; + CA + CB on FINAL23b +0.000012 | none - full fit (coded) only on Siddhant's pick; latent_u4_v6 upweight dead | Claude Code | closed |
| timescreen | Deep-research ideas 1-7 + round 2: anything that stops the model learning WHEN a row happened (drifting column combinations, absolute timestamps) generalises forward better | stable-core XGB 6 seeds V2 **0.84124** (sid XGB 0.84100); drift_pruned 0.84089, bagcs 0.84097, negds 0.84100, dart 0.83956; TS_A (22-leg equal mean) **0.84184** (+0.00010 vs S1) (LOG #165, #171, #175) | round 2: timestamp drop + PCA block summaries (running), then stable core x N1b columns, drift-robust CatBoost; full refits of the 5 XGB legs before the final files (Siddhant: later) | Claude Code (CPU + Modal modal-acct-c, <= 3 GPUs, keep >= $10) - work/timescreen/ | promising |
| arsen-prune | The verified drift-pruning (137 cols: +0.00015 XGB, stable-core leg 0.84124 vs 0.84100) also helps Arsen's GBDT legs, so it lands in 5 more of TS_A's 22 equal-mean legs (1/n dilution) | DEAD: all 5 Arsen GBDT legs lose 0.0004-0.0008 solo when pruned (d5 .84013 vs .84058, d8 .83983 vs .84042, d3 .84020 vs .84063, cat .83906 vs .83983, lgb .84020 vs .84077); TS_A swaps -0.000008..0 (LOG 21:17) | per leg pruned vs unpruned twin (same seed, same GPU), V2 solo + h1/h2 + 8 blocks, then swap into TS_A; CatBoost cb left to timescreen (cbcore already run there) | Claude Code (Modal modal-acct-c, 1 GPU job) - work/arsen_prune/ | dead |

Status values: exploring / promising / dead. Dead paths stay in the table
with their numbers.

## Allocation notes — dreaming pass #1, 2026-11-23

Effort order until the next pass: cv-pipeline baselines → gbdt-baseline
landing its queued versions → nn-embeddings first run → lenovo-local on
demand for blends → catboost-categoricals only once CV can judge it.
Rationale lives in LOG entry #11 ("Dreaming pass"); the distilled rules
are in LESSONS.md. Allocation only — no technique directives.


## Allocation notes - dreaming pass #2, 2026-11-23

Effort order until pass #3: (1) cv-pipeline FE ablation wave on Modal
(modal_cv.py) - every win/lose decided by fold MEAN, target 0.90;
(2) gbdt-baseline: land v4 (raw dims, NO TE) cleanly - the cleanest
untested lever, blocked twice by the Kaggle session cap;
(3) catboost-categoricals UNSTARVED as a CV config: native categoricals
+ past-only author/item TE (lit review #1), judged by CV only;
(4) gbdt-zoo restarts on Modal only, after the static_block num_cols
fix, every individual result recorded in results.md;
(5) nn-embeddings STARVED for new training until the CV/OOF pool
explains the NN public-transfer gap (NN v2 fixes did not beat v1;
both NN blends regressed on public). Rationale in LOG dreaming
pass #2 entry.

## Allocation notes - dreaming pass #3, 2026-11-23

Evidence since pass #2: every FE variant on the current surface lands
0.82033-0.82077 (prod/tepast/block all neutral, block slightly negative);
raw dims double-verified NEUTRAL for fixed-config GBDT (Kaggle A/B
replication + v4c OOT 0.82174); zoo2 SMOKE lgb_f1_a = 0.80002 with
best_iter=1 on all folds (runner early-stop suspect, not a model verdict);
FE wave-2 (regime, tepreg) still running on Modal.
Effort order until pass #4 (due at LOG entry #45):
(1) cv-pipeline: collect regime/tepreg verdicts; then STOP ablating this
feature surface - it is saturated for fixed-config GBDT. CV effort moves
to model-side configs inside the harness (XGB/CatBoost variants) and to
scoring the NN leg in the harness so the OOF pool can judge it.
(2) OOF pool + Caruana greedy selection in probability space becomes the
main line once >=3 diverse OOF legs exist - it is the only remaining
mechanism that can move the fold mean without new information.
(3) catboost-categoricals: owned by agent2 per human/notes brief
(2026-11-23 12:22); grind cron does not duplicate it.
(4) gbdt-zoo: GATED - fix/verify the zoo2 runner early-stopping
(best_iter=1) on the SMOKE legs before any batch launch; xgb/cat SMOKE
legs were never actually running (12:32 misattribution, corrected 12:37).
(5) nn-embeddings: remains STARVED for new training until its OOF/CV
verdict exists; v4c + blendA/blendB candidates stay HELD for Siddhant
(submission ban; today 5/5 used).
Compute note: Modal profile siddhantchaudhary036 is spend-limited;
modal-acct-main is the active profile. Rationale in LOG dreaming pass #3.


## Allocation notes - dreaming pass #4, 2026-11-23 (Claude Code)

Evidence since pass #3 (LOG entries 36-41, plus the run JSONs of sid/ and
nn-pipeline, which share the walk-forward folds K1/V1/K3/V2):
- XGB on the same F1 features beat LightGBM by +0.0104 CV (harness). The
  LightGBM line early-stopped at 38-69 trees on native ID categoricals, so the
  pass #3 verdict "feature surface saturated, stop ablating" was a model cap,
  not a data verdict. It is withdrawn.
- Correct (off-diagonal) user x video embedding crosses: univariate AUC up to
  0.779 (research 15:53); in-model +0.0061 on 4/4 walk-forward folds for XGB
  (0.83172 -> 0.83778), and the NN's engineered block is worth +0.0054.
- Walk-forward frontier: nn-pipeline TabM bins32 0.83903, sid XGB
  base+emb_cross (raw dims dropped) 0.83816. NN v0 vs XGB base: rank corr
  0.966-0.969, blend +0.0004..0.0006 over the NN.
- No walk-forward model has a public score. Public best is still 0.81647.

Effort order until pass #5 (due at LOG entry #52; ~54h to deadline):
(1) merge - unclaimed, top priority, cheap (CPU). Fold contract = the scheme
    the strongest legs already share (walk-forward K1/V1/K3/V2). A leg earns
    blend weight only with OOF on that contract.
(2) Public transfer reads - human task (human/tasks/20261123-1735-...): first
    day-2 slots go to single legs, then blends.
(3) nn-pipeline - promising; keep going to final_fit. sid/ XGB continues in the
    human's workspace (not a hive path) and is a merge leg.
(4) Structurally different legs: transformer (claimed 17:45, Claude Code,
    work/transformer/) and retrieval (forked, unclaimed). At most these two at
    once. Prefer an unused Modal account per path: transformer, nn-pipeline
    and sid/ all sit on modal-acct-s, so one spend limit can stop all three.
    Cut-off to enter the blend: OOF + test predictions by Wed 25 Nov 12:00 IST.
(5) Dead: gbdt-baseline, cv-pipeline, nn-embeddings, lenovo-local (numbers
    kept in the table). STARVED: gbdt-zoo on harness folds. catboost claim stale.
Compute: siddhantchaudhary036 and modal-acct-a are spend-limited; modal-acct-s
is in use by nn-pipeline and sid/; modal-acct-b, modal-acct-c,
modal-acct-k have no logged runs yet (balances unchecked). Rationale
in LOG dreaming pass #4.


## Allocation notes - dreaming pass #5, 2026-11-24 01:10 (Claude Code)

Evidence since pass #4 (LOG #43-#56):
- nn-pipeline: k32 kept (4-fold 0.83936, +0.00034). Not kept: W4 input arms (6/6), config bags (#51, worse than seed bags) and c4_hct (V2 -0.00081, #56). That is 1 keep in 16 arms since 17:35.
- A V2-only screen agrees in sign with the 4-fold verdict on 14/15 arms, at 32% of the cost (#51).
- Day-1 public 0.81647 is unchanged. No walk-forward leg has a public read.
- Compute: three Modal workspaces were disabled by spend limits (23 Nov). Kaggle T4 delivered 0 GPU-minutes (queued 70+ min twice). modal-acct-k now hosts both transformer and nn-pipeline, at Siddhant's explicit permission (24 Nov).

Effort order until pass #6 (due at LOG entry #67; ~47h to deadline, blend cut-off Wed 12:00):
1. **merge**: unclaimed for 7.5h and the only path that produces a submission. RAISE; needs an owner. Siddhant's 20:00 note says only the ensemble goes public.
2. **nn-pipeline**: KEEP. Strongest leg. Its owner's scope is the NN only (21:40). It must hand over a 4-fold OOF + full-train test before the cut-off.
3. **transformer**: KEEP, bounded by its $15 cap. The T1 (K3) result decides whether it continues.
4. **retrieval**: STARVED. Its smoke scored 0.7835, below logreg's 0.8067 (#47), and it has no GPU.
5. **Dead:** gbdt-baseline, cv-pipeline, nn-embeddings, lenovo-local, catboost-categoricals (0 runs, unclaimed), gbdt-zoo (5-block folds cannot merge; the GBDT family is covered by sid/ XGB on the merge folds).

Stale pass #4 text withdrawn:
- "first day-2 slots go to single legs": withdrawn by the 20:00 human note.
- "nn-pipeline: keep going to final_fit": done in #46.
- "transformer, nn-pipeline and sid/ all sit on modal-acct-s": no longer true.


## Allocation notes - dreaming pass #6, 2026-11-24 03:00 (Claude Code, sid/ XGB session)

Evidence since pass #5 (LOG #58-#74):
- nn-pipeline: 5 greedy steps, ~$7. WSD rejected (worse seed ensembles), NCL / HCT aux / ranking loss neutral or negative, one adoption: adapter init +0.00025 4/4 -> c5, reproducible 4-fold 0.83949 (fixed E4, M=2). It also found that oracle-epoch numbers flatter by ~+0.00005 at M=2.
- transformer: path champion tf_sup 0.83672 on 4 folds = TabM -0.0026; FT-T recipe -0.00003; SSL joint loses the K3 screen -0.00044. ~$2 of its $15 cap.
- sid/ XGB (#74, not a hive path): greedy round 0.83816 -> 0.83988 (forest3, lr 0.05, latent sums, depth 6). Its 4-fold numbers early-stop on the fold's validation rows, so they are mildly optimistic, like the NN's oracle numbers.
- Both leading legs are now in sub-+0.0003 territory: the last 10 NN arms gave 1 adoption (+0.00025), and sid XGB's last 6 steps gave <= +0.00015. That is a polish loop on both legs (nn-pipeline flagged itself at #66).
- merge is still unclaimed, ~13h after pass #4 raised it. No walk-forward leg has a public read. Neither leg's current champion has full-train test predictions. Blend cut-off: Wed 25 Nov 12:00 IST (~33h).

Effort order until pass #7 (due at LOG entry #85):
1. **merge**: RAISED a third time; it needs an owner now. It is the only path that produces the final submission, and both of its legs exist on the contract.
2. **Test predictions for the two leading legs come before more polish:** nn-pipeline's final c5 refit and sid XGB's final_fit (the latter waits for Siddhant's OK, ~$0.85).
3. **nn-pipeline**: KEEP, time-boxed. Polish screens resume only after its final test predictions exist.
4. **transformer**: KEEP, bounded by its remaining $15 cap. Its value is now as blend diversity (corr ~0.92 with XGB), not standalone strength; after the queued K3 screens, the blend check on the merge contract decides whether it continues.
5. **retrieval**: STARVED (unchanged). **Dead:** unchanged from pass #5.

Heuristics now wrong:
- "XGB trails the NN on the contract" (passes #4-#5: 0.83816 vs 0.83936): it no longer holds (0.83988 vs 0.83949 reproducible; both have caveats).
- "+0.0003 decides adoption": both active legs adopted 4/4-consistent sub-bar gains (sid XGB at Siddhant's direction, nn-pipeline as a documented exception), and the two sid gains added up. LESSONS has the history.
- "H100 is the cheaper card": true for the TabM NN, false for GPU XGBoost (L4 is enough, identical results). LESSONS has the history.


## Allocation notes - dreaming pass #7, 2026-11-24 05:50 (Claude Code, transformer session)

Evidence since pass #6 (LOG #76-#88):
- nn-pipeline (~$9 today): c5 holds at M=4 (V2 0.84076, +0.00019 over c4); independent member batches (-0.00032) and k64 (-0.00014) rejected, both by raising seed correlation; c5 FULL refit started, then stopped by Siddhant ("dont do full refit rn"); NN2 PairTower designed, waiting on his go-ahead.
- transformer (~$8 of $15): 7 one-change K3 screens, all within seed noise (+-0.0005); 6 seeds on 4 folds 0.83888 (TabM c4 -0.00048, 0/4 folds). The 1/M curve fitted on 1-2 seeds predicted 4 and 6 seeds within 0.00004; limit ~0.8393.
- Siddhant, 03:18 / 03:50: no full refits (nn-pipeline and transformer). No walk-forward leg has champion test preds; none can get them by refit without his word.
- merge: still unowned (~16h since pass #4 raised it). Three legs now hold 4-fold OOF on the contract: sid XGB 0.83988, nn-pipeline c5 0.83949, transformer 0.83888. Blend cut-off Wed 25 Nov 12:00 IST (~30h); deadline Wed 23:59 (~42h).

Effort order until pass #8 (due at LOG entry #99):
1. **merge**: RAISED a 4th time; unowned. Its inputs exist (3 legs, 4-fold OOF each).
2. **Test-prediction route**: a human decision now (refits are off). Concern note human/tasks/20261124-0550-concern-test-pred-route.md. Pass #6 item 2 ("test preds before more polish") is withdrawn as written: it assumed refits.
3. **nn-pipeline**: KEEP; next task waits on Siddhant (NN2 go-ahead).
4. **transformer**: KEEP, bounded by the remaining cap (~$7). The seed axis is spent (measured, not assumed): no more same-config seeds; remaining cap goes to challengers only, or is left unspent.
5. **retrieval**: STARVED (unchanged). **Dead:** unchanged from pass #5.

Heuristics now wrong:
- "transformer is 0.0026 below TabM; its value is only blend diversity" (pass #6): that was single-seed variance. At 6 seeds it is 0.00048 below.
- "transformer corr ~0.92 with XGB" (pass #6): never measured on the contract for the seed-averaged model; treat as unverified.
- "test preds via final refits before polish" (pass #6): refits are off by Siddhant's word (human note wins).


## Allocation notes - dreaming pass #8, 2026-11-24 13:15 (Claude Code, merge session; early, at Siddhant's request)

Evidence since pass #7 (LOG #90-#98):
- merge: the 4-leg full-fit blend scored **0.83495 public** (+0.01848 over 0.81647). It is the first public read of any walk-forward model. CV is 0.84048, so public sits 0.0055 below CV.
  - Arsen's public compliant pipeline shows the same drop: holdout 0.8405, public 0.8340 (research-findings section 3).
  - Every day-1 LightGBM pair landed 0.0066-0.0073 below OOT.
- 0.83495 sits inside the visible compliant block (0.8337-0.8360; Arsen 0.83537). Siddhant's target is >= 0.84 public: +0.005, above every visible compliant score.
- The blend gain comes from XGB x TabM. Dropping one leg at a time: XGB -0.00044, TabM -0.00024, CatBoost -0.00003, transformer -0.00001.
- Last 20 entries: every single-change gain < 0.0005. This is the third pass in a row to see a polish loop.
- Muse's catch-up (13:10):
  - retrieval and dcnv2 are COMPLETE in a sandbox (150k ties: 0.8258 / 0.8257). The feature surface, not the head, sets the ceiling.
  - New blend path: DCN on the merge contract. V2 screen: DCN solo 0.83536-0.83586, corr 0.9636 with c5. Equal weight costs -0.00055..-0.00072; the best grid weight (0.15) gives +0.00018, diagnostic only.

Effort order until pass #9 (due at LOG entry #109; ~34h to deadline Wed 23:59, blend cut-off Wed 12:00):
1. **The CV->public gap** (0.0055, 10x a polish step) **outranks more polish.** No path owns it; open to fork (suggested slug `horizon-gap`).
2. **merge**: KEEP (Claude Code). It owns the blend and submission pipeline and re-blends cheaply when a leg changes.
3. **blend (Muse, DCN on the contract)**: KEEP. It is the only new leg being produced on the contract. merge re-runs Caruana with DCN in the pool when its 4-fold OOF lands.
4. **sid/ XGB** (weight 0.50) and **nn-pipeline** TabM (0.31): KEEP as the blend's carriers. Same-architecture polish is STARVED until item 1 has a read. A structurally different challenger (e.g. NN2, designed, never run) is Siddhant's call.
5. **transformer**: STARVED (blend value -0.00001 measured). **retrieval, dcnv2**: closed (complete, sandbox only).
6. **Public slots**: no single leg has ever been read on public. Spending 1-2 slots on single legs is Siddhant's call (his 20:00 note says ensembles only). See human/tasks/20261124-1315-concern-cv-public-gap.md.

Heuristics now wrong:
- "CV 0.84 means near 0.84 public": public runs ~0.0055 below walk-forward CV.
- "A decorrelated leg earns blend weight": the least correlated legs added ~0; the gain is from the two strongest, differently built legs.
- "No full refits" (pass #7): superseded by Siddhant at 10:35. All 4 legs have full fits and saved models.
- "merge needs an owner" (passes #4-#7): owned since 10:30.
- "Retrieval and DCN have no fold OOF" (merge 10:40): DCN fold OOF is now in production (Muse's blend path).



## Allocation notes - dreaming pass #9, 2026-11-24 16:20 (Muse ran the pass at LOG 16:15; Claude Code completed PATHS / LESSONS / watermark)

Evidence since pass #8 (LOG #100-#117):
- nn-pipeline: NN2 PairTower solo -0.0039 vs c5, corr 0.973, no segment where it wins -> closed; NN GPU parked by Siddhant (14:25). ~$9.8 today.
- sid/ XGB: one-fold TPE winner +0.00057 on K3, -0.00007 on unseen folds -> rejected; embedding pass (bilinear, watcher prototype, linear score) all <= 0 -> embedding block saturated.
- Muse: DCN fixed-epoch blend +0.00028 held-out (4/4), below the bar -> not adopted; retrieval, dcnv2 and blend paths COMPLETE; feature-semantics audit closes "hidden IDs / variable-length lists".
- transformer: LR 3e-4 -> 6e-4 adopted (+0.00089 4/4, single seed 0.83760); 12 other arms within noise; GPU stopped (~$13).
- CV->public gap: no AUC decay with horizon to ~40 h, and validation user novelty already matches test (nn 14:20, sid 14:15); neither explains the 0.0055.
- Siddhant: target CV 0.842-0.843 (15:11); wrap-up ordered, endgame decisions are his + the merge owner's (16:11). Last 20 entries: 1 gain >= 0.0005 (transformer LR); fourth pass in a row to see polish-level steps.

Effort order until pass #10 (due at LOG entry #128; deadline Wed 25 Nov 23:59 IST):
1. **merge**: KEEP, sole active value path. Merge-2 inputs on file: sid XGB+pca with CatBoost (+0.00024), c5 at M=4, transformer tf_sup 6-seed (sup_lr6 exists at one seed only), DCN only if Caruana selects it.
2. **Leg upgrades that need GPU** (sup_lr6 seed bag + full fit; c5 M=4 full fit if not done): Siddhant's call, judged by the merge's leave-one-leg-out, not standalone.
3. **nn-pipeline**: PARKED. **sid/ XGB**: embeddings CLOSED. **transformer**: STARVED (champion banked). **Muse paths**: COMPLETE.
4. The CV->public gap stays unexplained by horizon and user novelty; no path owns it.

Heuristics now wrong:
- "The transformer is on a regularisation-insensitive plateau; only seeds move it" (passes #7-#8): it was a learning-rate problem (+0.00089 from LR alone).
- "The CV->public gap is a horizon effect": AUC is flat out to ~40 h after the fit window.
- "Validation is too easy on returning users": 94-97% of validation users are new, as in test.

## Allocation notes - dreaming pass #10, 2026-11-25 00:20 (Claude Code, early, Siddhant's request)

Question: why does Arsen's public ensemble beat ours, and why did we not get there sooner (LOG pass #10 entry has the numbers)?
- On his exact split: his blend .84162 vs our Caruana .84129. His NN (TabM-mini top250) .84102 vs our c5 .84032. Our XGB .84077 beats his .84050.
- His edge is NN strength plus 5 legs of equal strength. Blend method and features are not the reason.

Effort order until pass #11 (due at LOG entry #133; deadline Wed 25 Nov 23:59 IST):
1. **arsen-port (NEW fork)**: Arsen v2's 5 models (XGB d3, LGB ordinal, TabM-mini rich/raw/top250) on our 4 folds with per-fold category maps -> Caruana with our legs. Gate: honest H2 then H1. GPU: Siddhant's GO, queued behind the active GPU job.
2. **merge**: KEEP (assembly + final picks).
3. **stack**: CLOSED (#122). **drift**: done (#120). **nn-pipeline**: no owner; its open lever (tabm-mini, top-k input selection) is inside arsen-port.
4. tabr / dcn / sid LGB legs: continue only through their declared gates; none outranks arsen-port.

Heuristics now wrong:
- "NN inputs are saturated" (W4): only additions were screened, never removals.
- "New architectures are where blend diversity comes from": the measured gains came from strong variants of existing families.

## Allocation notes - dreaming pass #11, 2026-11-25 01:35 (Claude Code, early, Siddhant's request)

Since pass #10 (#124-#127): V2 became the only CV; tabr closed at the blend gate (solo +0.0022, blend -0.00001);
sid LGB legs built + smoked, then put on hold; RealMLP opened by Siddhant (one V2 run, code budget < $1).

Effort order until pass #12 (due at LOG entry #138; deadline Wed 25 Nov 23:59 IST):
1. **arsen-port**: still the highest expected value (strong, equal-strength legs). Keeps the krishna GPU slot.
2. **realmlp** (Siddhant-directed): fixed budget = code checks < $1 + ONE full V2 run on modal-acct-c. No second
   V2 run, seed bag or full refit before the V2-half blend gate says it adds to the merge legs.
3. **merge**: KEEP (assembly + final picks).
4. sid-lgb-legs: parked. tabr / stack: dead. dcn: parked. drift: done.

Heuristics now wrong:
- "The keep rule is 4 folds, 3/4 up": V2 only since 00:45 (+0.0003 on V2; blend weights on V2 halves).
- "A new Modal workspace behaves like the old ones": modal-acct-c had no L4 capacity for 8 min and needs a pinned image builder.

Where time went since #10: tabr GPU screen ~$0.9 (closed); sid LGB legs ~$1 (on hold); RealMLP setup ~45 min of
wall time on tooling (path rewrite in upload, image-builder version, L4 capacity), $0.01.

## Allocation notes - dreaming pass #12, 2026-11-25 02:25 (Claude Code, early, Siddhant's request; realmlp only)

realmlp so far (#127, #129, #130): full V2 run 1 0.83971 (nn c5 0.84034, xgb 0.84100), blend gate FAIL (+0.00001, Spearman 0.99
with nn); 22 recipe arms at 300k rows: only n_ens moved it (+0.0009). Spend ~$0.8 incl. tooling; full run 2 (24 epochs) running.
- What paid off: free CPU smoke + $0.01 GPU screens caught 3 pipeline bugs before any full run; the ensemble axis; T4 pricing.
- Where time went: ~45 min Modal tooling on a fresh workspace; 22 arms of default-tuning that landed in noise.
- Allocation: realmlp keeps a small budget (~$1-2 more) for (a) the 24-epoch full run (Siddhant's "spam epochs" test) and
  (b) the ensemble axis at full scale. Recipe screens on the same 797-column surface are STARVED: 22 arms, 0 above noise.
  realmlp enters the merge only through the V2-half blend gate (>= +0.0003). arsen-port stays first overall.
- Heuristics now wrong: "every epoch still rises -> train longer" (schedule artefact); "low Pearson logit corr = diversity" (LS scale).

## Allocation notes - dreaming pass #13, 2026-11-25 10:45 (Claude Code, early, Siddhant's request; full LOG re-read #1-#137)

Clock: leg cut-off 12:00 IST today, deadline 23:59 IST; 5 submissions today (reset 05:30), 0 logged so far.
Best public 0.83529 (equal mean of 19 full refits); compliant lead 0.83609 (-0.0008).

Paid off, whole competition (measured):
- Surface changes on day 1-2: XGB over capped LightGBM +0.0104 CV; correct off-diagonal embedding crosses +0.0061 (XGB)
  / +0.0054 (NN); the walk-forward fold contract + Caruana merge: first walk-forward submission +0.018 public.
- Importing strong external compliant pipelines whole: Arsen v2 +0.00043 held-out, Arsen v1+v2 ~+0.0003 public.
- Free CPU diagnostics that closed questions in minutes (novelty, horizon, drift AV, neighbour context, offset check).
Where hours/money died (blend value ~0 each):
- Single-leg polish on the shared 797-column surface since 24 Nov 14:00: transformer ~$13, nn-pipeline arms ~$9.8,
  RealMLP 34 arms ~$3, tabr ~$7.8 (solo +0.0027 total, blend weight 0), stacker, PairTower, DCN. Process losses on
  day 1: ~7h Kaggle polling, a capped CV harness until 15:53, 3 of 5 day-1 slots on regressions, merge unowned ~17h.
Effort order until the deadline:
1. **merge**: TOP and the only path that should consume hours now: final submission picks from the existing
   full-refit legs (registry), 5 slots today. It decides combiner and leg set; this pass does not.
2. **arsen-port / external code**: second. One re-pull of public compliant code before the 12:00 cut-off is the only
   remaining source of legs that has moved public; anything pulled after 12:00 enters only with merge's agreement.
3. **No new GPU leg work after 12:00**: tabr, realmlp, transformer, nn-pipeline, dcn, sid-lgb-legs, stack STARVED.
   Their saved V2 + test preds stay available to merge. Full refits only for legs merge asks for, with Siddhant's OK.
4. drift: done. Concern note: human/tasks/20261125-1045-concern-inhouse-legs-flat.md.
Heuristics now wrong:
- "A solo gain on a leg buys blend weight" (tabr C23 +0.00027 solo -> weight 0; RealMLP r3 0.83987 = r2, w .02 -> .05).
- "Caruana weights beat fixed equal weights on public": equal mean 0.83529 vs Caruana 0.83491 / 0.83495.
- "+0.0003 keep bar": replaced by the any-positive-V2-gain rule (Siddhant 02:30-02:40).

## Allocation notes - dreaming pass #14, 2026-11-25 11:30 (Claude Code, early, Siddhant's request)

Scope: entries since pass #13 (#139 hct-odst, #140 tabr research) read in full, plus the in-house NN-leg line
(#125-#135, #139) re-read against pass #13's full-LOG verdict (one hour old).
Since #13:
- hct-odst (#139): the HCT 11th-place NN near-verbatim, V2 0.83659, its BCE twin 0.83646, Caruana weight 0. ~$0.2 and
  ~40 min. Value = a closed question (the untested network part of the HCT recipe), not a leg.
- tabr research (#140): free CPU probes closed retrieval (0.5-0.7% of V2 rows have a seen user or video; kNN
  correction negative in 12/12 settings). Proposal N1 needs GPU and Siddhant's call.
- fe_hunt (11:00 claim): local-CPU feature hunt on the XGB, Siddhant's ask; the only in-house work still producing
  new inputs rather than new learners on the same inputs.
In-house NN ledger on the shared 797-column surface (blend weight in ours4 Caruana, V2 halves):
  TabM nn c5 0.27 | transformer 0.02 | RealMLP r3 0.05 (+0.00006) | TabR C23 0 | HCT-ODST 0 | PairTower, DCN 0.
  Five new learners since 24 Nov, best +0.00006. A learner swap is not the bottleneck; inputs and imports are.
Effort order (pass #13 order stands; this pass only closes rows):
1. merge: TOP, final picks, 5 slots today.
2. external code re-pull before 12:00 (arsen-port).
3. fe_hunt: may finish its CPU arms before 12:00; any GPU or refit needs Siddhant's OK and merge's agreement.
4. realmlp: DONE (preds on file). hct-odst: DEAD. tabr, transformer, nn-pipeline, dcn, sid-lgb-legs, stack: STARVED.
Heuristics now wrong:
- "Lower correlation with the GBDTs = blend value": HCT-ODST had the lowest NN correlation (0.976) and weight 0,
  because it was 0.0045 weaker. Diversity buys weight only at near-equal strength.
- "A recipe that jumped a public LB elsewhere will jump ours": the HCT gain came from loss-metric fit on 28k censored
  rows; ours is 1.5M rows, one binary label, global AUC.

## Allocation notes - dreaming pass #15, 2026-11-25 14:05 (Claude Code, early, Siddhant's request)

Scope: entries since pass #14 (#142 tabr N1, #143 tabr path dream #2, #144 counter stress), plus the unlogged work
visible in the tree (fe_hunt runs.jsonl, work/lr_offset/, work/monotone/).
Since #14:
- N1 (#142): neighbour aggregates into XGB, solo -0.00027, full-pool blend +0.00007 (w 0.19). It replaces xgb's weight
  rather than adding to it (#143). Test preds need a full fit = Siddhant's OK.
- Counter stress (#144): free, ~15 min. It closed the last cheap drift hypothesis: rescaling or destroying feature255-286
  moves V2 by <= 0.0001. The drift-hedge second pick built on scale-free counters is OFF. Pick 2 comes from merge's
  existing legs.
- fe_hunt (no LOG entry yet): 20 harness runs, 10:50-13:35. Best pr_res30 0.83822 vs base 0.83791 (+0.0003, 2 seeds,
  450k-row harness) and dn_nk +0.00008 on top. The only in-house line still producing new inputs; it has not been logged.
- work/lr_offset/ and work/monotone/ exist with results but no PATHS row, claim post or LOG entry (PROTOCOL: claim first).
Effort order to the deadline (10h left):
1. merge: TOP. Final 2 picks from the full-refit legs on file. The drift hedge is no longer a candidate pick.
2. fe_hunt: log the 20 runs now. One confirm of pr_res30(+dn_nk) only if it can reach a GPU retrain (Siddhant's OK)
   by ~16:00; otherwise close it as history.
3. N1 full fit: only if merge wants it in a pick and Siddhant OKs ~$0.5.
4. lr_offset / monotone: owners post a claim and log results, or the folders are treated as scratch.
5. drift: DONE (closed twice: AV/horizon 24 Nov, counters 25 Nov). Everything else STARVED as in #13/#14.
Heuristics now wrong:
- "A big median shift between periods = a scale drift the trees cannot extrapolate": on a bimodal feature the median
  jumps between modes on a small mixture change (here +5-10pp). Look at quantiles per window first.

## Allocation notes - dreaming pass #16, 2026-11-25 15:30 (Claude Code, early, Siddhant's request)

Scope: entries since pass #15 (#146 fe_hunt, #147 monotone-xgb), plus unlogged outputs: N1 fix batch on the bruno volume
(gate 0.84090 / prune 0.84075 / gate_prune 0.84097 vs ctrl 0.84100), n2_probe.json (pool +0.00006), lr_offset (claimed).
Since #15:
- Five XGB-recipe variants on the same 1771ead8 V2 surface in 3.5h. Best blend +0.00007 (N1). Everything else is
  +0.00001 / 0 / not blended. All are inside single-run noise.
- monotone-xgb (#147): DEAD. V2 -0.00013, w 0, and the horizon proxy contradicts the drift hypothesis.
- fe_hunt (#146): full-size +0.00014 solo vs its own control, +0.00001 in the blend. Pass #15's 16:00 bar is not met.
Effort order to the deadline (~8.5h left):
1. merge: TOP. Final picks from the legs on file.
2. lr-offset: run now (claimed, GPU free, ~$0.35), log, done. It is the last queued XGB variant.
3. Further XGB-surface variants: STARVED unless Siddhant asks (concern 20261125-1530).
4. fe_hunt: CLOSED as history. monotone-xgb: DEAD.
5. tabr N1: owner logs the fix-batch arms and n2 probe; full fit only via merge + Siddhant.
Heuristics now wrong:
- "Marginal monotone dose-response = safe monotone constraint" (the loss sits in the fit tails, where the constraint binds).
- "Monotone constraints help trees under drift" (trees already extrapolate flat; 0.029% of test rows are out of range).


## Allocation notes - dreaming pass #17, 2026-11-25 15:40 (Claude Code, early, Siddhant's request)

Scope: #149 (tabr N1 fix batch), and the fe_hunt session behind #146 end to end (harness history, Modal full run).
State at 15:40 IST, deadline 23:59 IST:
- **Kaggle: 0 of today's 5 submissions used** (today's UTC day started 05:30 IST and runs to the deadline). The 2 final
  picks are not selected yet. Public LB is the only signal left that is not V2.
- Since pass #16, no change moved the blend beyond noise: N1 fix arms raise solo (gate_prune 0.84097) and lower blend
  gain (+0.000025 vs N1 original +0.000067); fe_hunt +0.00001 in the 19-model equal mean.
- Every leg variant since 24 Nov 14:00 lands in the +-0.0001 blend band. The equal mean of 19 legs dilutes a one-leg
  change about 19x; a change only reaches the blend if it is applied to most legs at once.
Effort order to the deadline (~8h left):
1. merge: TOP. Spend today's 5 slots and choose the 2 finals with Siddhant. Slots are the scarce resource now, not GPU.
2. lr-offset: finish and log if still running; nothing new queued behind it.
3. fe_hunt: CLOSED (pass #16 stands). Velocity arm never ran; it stays unrun. Preds + boosters on file
   (out/fe_hunt/full/) for merge if wanted.
4. tabr N1: DONE as a leg candidate (original arm). Full fit only via merge + Siddhant.
5. Every other path: STARVED.
Heuristics now wrong:
- "A cheap CPU harness ranks features if it uses the same rows and seeds": it must also match the champion's columns
  and stopping behaviour. Extra hashed-ID codes made it stop at ~80 trees and voided 6 runs.
- "Univariate gain over both parents ranks a ratio's value": the top ratios restated signal already in the row
  (+0.00007); ranking by relation to the base model's residual gave +0.00029 with the same column budget.

## Allocation notes - dreaming pass #18, 2026-11-25 15:35 (Claude Code, early, Siddhant's request)

Scope: #151 (lr-offset) + every offset / residual attempt in the LOG (5 attempts, 1 small positive).
Effort order to the deadline (unchanged from #17 except lr-offset):
1. merge: TOP. Today's 5 slots + the 2 final picks with Siddhant.
2. lr-offset: DEAD (V2 -0.00194, pool +0.000016 at w .02; not a leg). Preds + boosters on file for completeness.
3. XGB-surface variants: CLOSED, nothing queued. 6 variants since 12:00, best blend gain +0.00007 (N1).
4. Everything else: as #17.
Heuristics now wrong:
- "An offset avoids the stacking trap" (offset -0.00194 vs feature -0.00013 for the same score).
- "Non-drifting inputs make a leg hold out of time" (loss flat across 0-14 h).

## Allocation notes - dreaming pass #19, 2026-11-25 17:50 (Claude Code, due at #163)

Scope: entries #154-#165 (tabr close-out, N1 full fit, class/50-50 blends + 3 public scores, N1b, timescreen).
What paid: the only new leg-strength gain since fe_hunt is the drift-pruned XGB (+0.00015 / +0.00009 over fe_new,
2 seeds, full size). Where hours died: 7 fixed-weight blends of the same models (public 0.83525-0.83529, a 0.00004
spread = noise); TabR research rounds 4-5 (closed, tabr2 hurts the equal mean).
Effort order to the deadline:
1. merge: TOP, final selection. The last 2 slots are held for N1b + timescreen (Siddhant 17:30).
2. timescreen: HIGH. Finish the chow queue (pruned seeds, bags, stable core, DART); feed new legs to merge.
3. N1b (tabr path, krishna): run as Siddhant set it; enters only through the pseudo-horizon gate.
4. Arsen extra seeds: STARVED on cost (blend +0.00001..+0.00002). V2-only partials stay on tf-sharechat.
5. Blend re-weighting on the current model set: DEAD (exhausted, LOG 17:40).
Heuristics now wrong:
- "Counters 255-286 are not a drift lever" (pass #16/#17, from the stress test): removing the drifting blocks
  together, with fit-window early stopping, gained +0.00015 at full size. Stress-on-a-trained-model and
  remove-and-refit answer different questions.
- "CPU harness seed noise is +-0.00007" (fe_hunt): at eta .1 / ~100 trees, 8 of 9 single-block drops beat base by up
  to +0.0004. Use full size, 2 seeds, for decisions.

## Allocation notes - dreaming pass #20, 2026-11-25 19:05 (Claude Code, early, Siddhant's request)

Scope: entries #166-#169 (timescreen rank:pairwise dead x2; N1b arm A).
What paid:
- **N1b arm A**, the point-in-time fix of N1's neighbour features (training rows past-only, like serving).
  - XGB alone 0.84116 vs 0.84100 (+0.00016, 7 / 8 blocks, largest in the latest blocks); equal mean +0.000066 (8 / 8).
  - The first cross-row / retrieval artefact to add leg STRENGTH. ~$1 on krishna.
- The free pseudo-horizon fold: step 0 settled N1's blend safety at aged banks (equal mean flat at +0.000047).
Where hours died:
- XGB rank:pairwise (dead twice, ~$0.25).
- N1b's move off bruno (out of credit): ~45 min wall on data staging, then found that krishna's tf-sharechat already
  held a byte-identical cache.
Effort order to the deadline:
1. merge: TOP, final selection (2 slots held for N1b + timescreen, Siddhant 17:30).
2. **N1b: HIGH.**
   - Finish arms A / B (same krishna job, ~19:15) and the pass table.
   - Full fit of the winner on krishna (~1 h) -> test csv to merge by ~20:45.
   - It replaces N1 in every composition if its full fit verifies.
3. timescreen: HIGH (chow queue).
4. No new research paths before the deadline; TabR-as-a-leg stays closed.
Heuristics now wrong:
- "Neighbour / retrieval features can only add diversity, not strength": N1b arm A beats plain XGB alone.
- "A ±4 h exclusion window makes cross-row features serving-consistent": it removes request siblings but still lets
  training rows see future neighbours; past-only is required.
- "One GPU job at a time across all profiles": lifted by Siddhant 16:50 (chow <= 3 GPUs, keep >= $10).

## Allocation notes - dreaming pass #21, 2026-11-25 19:45 (Claude Code, early, Siddhant's request: all deep-research-idea work)

Scope: #165-#175 (timescreen rounds 1-2, rank:pairwise, segment audit, N1b A / B, passes #19 / #20).
Paid off (both are time hygiene): drift-pruning + stable-core XGB (leg +0.00024 solo over sid XGB, TS_A +0.00010 vs S1);
N1b past-only neighbours (A and B as two legs +0.000078 equal mean, flat across bank ages).
Died: rank:pairwise (-0.0040), segment offsets (sign flips), DART solo (kept only for +0.00001), extra regularisation,
grid denoising, CPU block ablations (noise). Hours died: chow data staging (~45 min), duplicate drivers / GPU backlog
(~20 min), the 16:50-17:20 stop-and-move between accounts.
Effort order to the deadline:
1. merge: TOP. Final 2 files; needs full-fit test preds for every new leg.
2. timescreen: HIGH. Round-2 arms (timestamps, PCA), then stable core x N1b columns, drift-robust CatBoost.
3. tabr / N1b: A and B full fits (Siddhant's go).
4. Full refits of the 5 drift-robust XGB legs: deferred by Siddhant (19:30), but required before TS_A-type files ship
   (their XGB legs are fit on [0, 1.15M) only; S1's xgb was a full refit).
5. Everything else: as #20.
Heuristics now wrong:
- "Block adversarial AUC 0.9 = the block's columns drift": univariate drift is <= 0.62 for every column; the block
  signal is a combination. Compress or prune combinations, do not assume single columns are bad.
- "Regularisation gain is used up" holds for params, not for inputs: the core still fingerprints time (0.938).

## affinity - label-free relative affinity features (Sam's report idea 3) - Claude Code, claimed 2026-11-25 19:58
- Hypothesis: trees cannot compute s - mu_item; explicit per-item / per-author z-scores of the top-5 latent sums
  (label-free, point-in-time t-4h) add signal over the stable-core 548.
- Plan: CPU fe_hunt harness (450k fit, all V2, 2 seeds), +/- DropoutNet 16% item mask; GPU (chow) only if both seeds gain
  on both halves; then blend gate vs TS_A. Kill: harness gain <= 0 or gate fails. Folder work/affinity/, out/affinity/.
- Status: DEAD (LOG 20:58): solo -0.00002 / +0.00001, TS_A blend +0.000005 / +0.000006 < +0.000025; h2 negative in every arm.

## aggrule - row-local aggregation rule for TS_A's legs (Sam's report idea 1) - Claude Code, claimed 2026-11-25 19:56
- Hypothesis: AUC is invariant to a monotone map of the final score, so only the per-row combine rule can matter;
  B6 prob mean beat logit mean (0.84183 vs 0.84179), hinting a power mean with p > 1 may help.
- Plan: CPU, V2 only. On TS_A's 22 legs: power means p in {0.5,1,1.5,2,3}, geometric, logit mean, per-row trimmed
  (drop 1 / 2 each end), per-row median. Pick ONE rule on h1, confirm on h2 + >= 6/8 blocks. Kill: h2 gain < +0.00003
  or sign flip. No files built. Folder work/aggrule/.
- Result (LOG 20:00): h1 pick power p=3, h2 +0.000030 but 4/8 blocks; p=2 h2 +0.000026, 5/8. Geometric / logit /
  trim / median all lose. Keep the probability mean.
- Status: dead.

## Allocation notes - dreaming pass #22, 2026-11-25 22:00 (Claude Code, due at #186)

Scope: #177-#189 (rate-of-decay study, privileged-info decision, aggregation rules, round-2 arms, final-rule decision,
drift-block ratios, arsen-prune 1-5 + verdict, affinity, timescreen full refits, N1b A/B full fits, TS_A_full files).
Paid off: full refits landed for every TS_A leg; N1b A and B as separate legs (+0.000025 next to TS_A).
Died: drift-pruning Arsen's legs (5/5 lose 0.0004-0.0008), affinity z-scores, drift-block ratios, power-mean
aggregation (p=3 not adopted), round-2 XGB arms.
Effort order to the deadline (23:59):
1. merge: TOP and only. Final 2 files from full-fit legs, plain probability mean (Siddhant 20:14).
   Ready: out/timescreen/blends/TS_A_full_23_n1bAB.csv (V2 0.84186); 24-leg version if the DART refit lands by ~22:50.
2. Everything else: STOP. No new arms; a new leg now cannot be full-fit and checked in time.
Heuristics now wrong:
- "Drift-pruning is a general fix": it is specific to our 767-col matrix; on Arsen's 1307-col set the same raw columns
  feed his engineered features and dropping them costs 0.0004-0.0008 per leg.

## Allocation notes - dreaming pass #23, 2026-11-25 22:30 (Claude Code, early, Siddhant's request)

Scope: #191-#197 (blendlab bench + method sweep + weight search, LOO of the final candidate, N2 fw54 + its full fit,
TS_A_full_24 final candidate).
Paid off: TS_A_full_24_n1bAB (V2 0.84187, all legs full-fit); N2 fw54 (feature54 weighted 3x: +0.00019 solo, full fit
verified; on TS_A + A + B: +0.000029); LOO: dropping Arsen's 3 XGB legs (d5, d8, d3_101) +0.000036..+0.00004 (7/8,
h2 CI > 0); weight search fitted on V2 h1 +0.00011..+0.00013 on h2 (CI lower bound ~0), hand rule +0.00006.
Died: per-leg calibration, z-scored logits (also non-compliant), rank averaging (OUT, row independence).
Effort order to the deadline (23:59):
1. merge: TOP and only. Pick the 2 final files with Siddhant from what is built; leave >= 30 min to build, check, submit.
2. Every other path: STOP (no new legs, no new full fits).
Heuristics now wrong:
- "N1b's gain is neighbour information": it is mostly feature54's presence under colsample 0.5 (neighbour columns are
  near-copies of it); feature_weights does it directly (N2).
- "Equal weights is the final rule": Siddhant lifted the Caruana / hill-climb ban at 22:45 (rank averaging stays out).
  V2 covers 0-13 h; test sits at a median 40 h, so fitted weights carry horizon risk that V2 cannot show.

## nn_mini - Arsen TabM-mini top-k (minitop250) taken deep - Claude Code, claimed 2026-11-25 22:50
- Hypothesis: input selection (k), recency fine-tune and cold-start handling raise the strongest NN leg (V2 0.84129 3-seed bag).
- Plan/brief: research/nn-time-gain-20261125.md. Code: work/nn_mini/. Siddhant 22:45: V2 only, no full refits.
- Best: k400 2-seed bag V2 0.84133 (+0.00003 vs minitop250 same seeds, noise); k150 -0.00021, rec24 ~0, epochs 25 = 0 (LOG 22:58, 23:07).
- Status: closed 23:07 (deadline; dreaming pass #24 froze model work). History dropout untried: needs an item/author column map.
