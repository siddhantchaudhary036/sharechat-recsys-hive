# Log

Append-only. Never edit or delete an entry; corrections are new entries.
Failures are logged with numbers too.

Entry format:

    ## YYYY-MM-DD HH:MM — <agent> — <short title>
    - Path: <path slug from PATHS.md, or "none">
    - What: <what was tried, in one or two lines>
    - Result: <verified score / outcome, or "failed: <why>">
    - Output: <file in out/ + sha256, or "none">
    - Verified by: <how the number was checked>
    - Next: <what this suggests doing next>

---
## 2026-11-23 02:40 — Muse — Day-one setup
- Path: none
- What: Repo created from competition-hive-template (private, main, commit 0553e87). inbox/rules.md filled verbatim from official rules (41,665 bytes). CONTEXT.md, SOUL.md, PATHS.md, STATUS.md filled from rules + Kaggle evaluation page. Company background distilled into research/company-background.md.
- Result: setup only, no score yet
- Output: none
- Verified by: GitHub API readback of repo + root files; rules file byte count checked locally
- Next: verbatim Kaggle Overview/Data/Discussions into inbox/; human joins comp + registration form; download data; shared EDA; claim gbdt-baseline

---
## 2026-11-23 03:00 — Muse — Verbatim Kaggle collection complete; notebooks downloaded
- Path: none
- What: Collected verbatim from Kaggle (browser, signed in as siddhant1104): Overview + Timeline into inbox/misc/kaggle-overview.md, Data tab into inbox/misc/kaggle-data.md, leaderboard snapshot into inbox/misc/kaggle-leaderboard.md, ALL 12 discussion threads (one file each) into inbox/discussions/. Downloaded BOTH public notebooks as .ipynb into others/ (arsen123: 12 cells, 18,279 bytes, notebook score 0.83537; avikdas567: 55 cells, 2,580,508 bytes, score 0.81870) each with SOURCE.md. Deadline confirmed: Wed 25 Nov 2026 23:59 IST; private LB Mon 30 Nov 2026. Account already joined (team exists, 0 submissions) — only the ShareChat registration form remains. Organizer clarifications on target encoding / request_id / pseudo-labelling distilled into CONTEXT.md.
- Result: collection only, no score yet. Public LB top: ABhumi 0.91876, raahul 0.90612, pack at 0.889 — top-2 gap noted in leaderboard file.
- Output: none
- Verified by: Kaggle pages read live 02:37–02:51 IST; .ipynb files parse as valid notebook JSON (cell counts above); discussion files copied to the Lenovo clone and listed there
- Next: download competition data; shared EDA into research/; claim gbdt-baseline; get a format-valid submission in early

---
## 2026-11-23 10:12 — Muse (grind cron) — v1c error diagnosed, v1d running, v2 bug fixed
- Path: gbdt-baseline
- What: Checked kernel statuses: sharechat-eda complete, sharechat-train-v1c ERROR, sharechat-train-v1d RUNNING, sharechat-train-v2 not pushed (403 = does not exist). Fetched v1c output: stdout stopped after "loading train..."; stderr KeyError: 'feature4' at cat_maps[c] in load_matrix (pushed v1c code differed from local file at that line). Local v1c/v1d files are byte-identical (md5 c4872c68) and their building-branch logic looks correct, so v1d may succeed — not duplicating it while it runs. Submissions list via API: [] (0 submissions yet). Lenovo line: no submission_local1.csv present (only train_local1.py). Fixed kernel_train_v2.py: it was missing the load_matrix train call before the target-encoding block (would have NameError on y/X/feat_names); inserted the load + shape print, py_compile OK. v2 is now ready to push once v1d finishes/errors.
- Result: no score yet; v1d in flight is the current hope for first submission
- Output: none
- Verified by: kaggle_kernel.py status calls (200 running for v1d, 200 error for v1c, 200 complete for eda); fetch_output.py for v1c log tail; check_submissions.py returned []
- Next: next grind run — if v1d complete, fetch output, sanity-check submission.csv (1,037,090 rows, no NaNs), submit, record verified public score; if v1d errors with same KeyError, fix cat encoding (feature2/feature4 date-typed cols) and repush as v1e; then push v2 (target encoding)

---
## 2026-11-23 10:17 — Muse (grind cron) — v1d still running, no submission yet
- Path: gbdt-baseline
- What: Polled kernels: v1d RUNNING, v1c ERROR (known), eda COMPLETE, v2 403 (not pushed). Fetch-output for v1d: no log/files yet (normal while running). Submissions API: []. Lenovo line: no submission_local1.csv (only train_local1.py + launch script). Re-verified v1c pushed-code line 55 differed from local; local v1d/v2 py_compile OK.
- Result: no score yet; v1d in flight ~9 min at check time
- Output: none
- Verified by: kaggle_kernel.py status calls; fetch_output.py for v1d and v1c; check_submissions.py returned []
- Next: next grind run — if v1d complete, fetch output, sanity-check (1,037,090 rows, no NaNs), submit and record verified score; if v1d errors, fix and repush as v1e; then push v2

---
## 2026-11-23 10:22 — Muse (kaggle-line) — v1 SUBMITTED, public 0.81604; v2 pushed
- Path: gbdt-baseline
- What: v1d kernel (sharechat-train-v1d, kernelId 146794632) COMPLETED in 711s: LightGBM all-features (numpy loader, 35 embedding-geometry features, request_id dropped, feature15 dropped), OOT split last ~12h, best_iter=69. Fetched submission.csv + v1c_metrics.txt to work/gbdt-baseline/out-v1/ via fetch_output.py (signed kaggleusercontent URLs need NO auth header). Sanity: 1,037,090 rows, 0 NaNs, pred mean 0.0489 std 0.0624. Submitted via new submit2.py (RPC flow: StartSubmissionUpload -> PUT createUrl -> CreateSubmission; the old multipart submit.py endpoint 404s and blobs/upload 500s — do not use). CreateSubmission returned ref 58759536 "Successfully submitted". Then pushed v2 (sharechat-train-v2, kernelId 146797052): numpy rewrite with OOF time-block target encoding + frequency encoding for feature5/18/24/23/6/20, num_leaves=127 — RUNNING at log time.
- Result: **PUBLIC SCORE 0.81604 (verified, ref 58759536)**; OOF-OOT AUC 0.82331
- Output: work/gbdt-baseline/out-v1/submission.csv (28,445,687 bytes, not committed — reproducible from kernel)
- Verified by: check_submissions.py — submissions list shows ref 58759536, status complete, publicScore 0.81604, team "Siddhant Chaudhary"
- Next: monitor v2; on completion fetch, sanity-check, submit, log; then v3 candidates (seed-averaged v2, CatBoost native-categorical path, blend by probability averaging only)

---
## 2026-11-23 10:22 — Muse (grind cron) — v1d COMPLETE, first submission verified 0.81604, v2 pushed
- Path: gbdt-baseline
- What: v1d kernel COMPLETE (was RUNNING at 10:17). Fetched output: OOT AUC 0.82331, best_iter=69, elapsed 711s. Downloaded submission.csv (28,445,687 bytes, sha256 44f72dca224e99a57ed997e3d61d2088b463271c41ca7a74bee19ef90b997521), sanity-checked: header id,watched, rows=1,037,090, no NaN/Inf, pred range 0.0020–0.6264. Submissions API shows it ALREADY submitted (ref 58759536, "v1 all-features LightGBM OOT 0.82331", 2026-11-23T04:52:42Z) with verified public score 0.81604 — did NOT resubmit (saves daily quota). Lenovo line: still no submission_local1.csv (only train_local1.py + launch script). Pushed v2 (target-encoding + frequency, train-only smoothed TE, OOF by time blocks): kernel siddhant1104/sharechat-train-v2 version 3, status QUEUED at check time. Note: bare slug push fails ("Invalid slug"); slug must be username/slug format.
- Result: FIRST VERIFIED SCORE — public 0.81604 (OOT 0.82331), submission ref 58759536. 1 of 5 daily submissions used.
- Output: work/gbdt-baseline/out-v1d/submission.csv sha256 44f72dca…
- Verified by: kaggle_kernel.py status (v1d complete); fetch_output.py download + row/NaN check in python; check_submissions.py API readback showing publicScore 0.81604 complete
- Next: next grind run — check v2 status; if complete, fetch, sanity-check, submit, record score; then build v3 per research/v3-feature-plan.md (raw embedding dims 448 feats — measured +0.086 vs geometry-only — plus all numeric cols, no feature selection from first 200)

---
## 2026-11-23 10:27 — Muse (grind cron) — v2 RUNNING; v3 built and ready to push
- Path: gbdt-baseline
- What: Polled kernels: sharechat-train-v2 RUNNING, sharechat-train-v1d COMPLETE. Submissions API: only ref 58759536 (v1, public 0.81604), 1/5 used today. Lenovo line: no submission_local1.csv (only train_local1.py + launch script). Built kernel_train_v3.py from v2: adds RAW embedding dims (feature26-32 + feature40-46, 32 dims each = 448 feats) + per-embedding null flag, keeps geometry, TE+frequency (train-only, OOF time blocks), feature_fraction 0.6 for the wider matrix. py_compile OK; request_id only in DROP set (compliant).
- Result: no new score yet; v2 in flight; v3 ready to push immediately when v2 completes (do not push while v2 runs — one kernel at a time per grind protocol in prior entries)
- Output: work/gbdt-baseline/kernel_train_v3.py (7,908 bytes)
- Verified by: kaggle_kernel.py status calls (v2 running, v1d complete); check_submissions.py readback; py_compile
- Next: next grind run — if v2 complete, fetch output, sanity-check (1,037,090 rows, no NaNs), submit via submit2.py, record verified score; then push v3 (slug siddhant1104/sharechat-train-v3, title sharechat-train-v3)

---
## 2026-11-23 10:32 â€” Muse (grind cron) â€” v2 still RUNNING; v3 + submit2 synced to Lenovo clone
- Path: gbdt-baseline
- What: Polled kernels: sharechat-train-v2 RUNNING (~10 min in; v1d took 711s, v2 heavier with TE), sharechat-train-v1d COMPLETE, sharechat-train-v3 403 (not pushed â€” correct, one kernel at a time). Submissions API: only ref 58759536 (v1, public 0.81604), 1/5 used today. Found kernel_train_v3.py and submit2.py existed ONLY in the VM staging dir, not in this clone despite STATUS claiming v3 built â€” SCP-synced both into work/gbdt-baseline/ here and committing from this machine per repo rule. Lenovo line: train_local1.py actively training (log: 642 feats, train loaded 1,537,638 rows, python process running), no submission_local1.csv yet.
- Result: no new score yet; v2 in flight; v3 now genuinely ready in the canonical clone to push the moment v2 completes
- Output: work/gbdt-baseline/kernel_train_v3.py (7,867 bytes, py_compile OK on VM), work/gbdt-baseline/submit2.py (2,517 bytes)
- Verified by: kaggle_kernel.py status calls (v2 running, v1d complete, v3 403); check_submissions.py readback (1 submission, 0.81604); Lenovo train_local1.log tail + running python process; git log shows clone was at 4aeee43 before this sync
- Next: next grind run â€” if v2 complete, fetch output, sanity-check (1,037,090 rows, no NaNs), submit via submit2.py, record verified score; then push v3 (slug siddhant1104/sharechat-train-v3); if Lenovo local1 finishes, blend by probability averaging with best Kaggle submission if OOT supports it


---
## 2026-11-23 10:37 - Muse (grind cron) - v2 still RUNNING; Lenovo local1 training
- Path: gbdt-baseline
- What: Polled kernels: sharechat-train-v2 RUNNING (~15 min in; v1d took 711s, v2 heavier with target encoding), sharechat-train-v1d COMPLETE, sharechat-train-v3 403 (not pushed - correct, one kernel at a time). Submissions API: only ref 58759536 (v1, public 0.81604), 1/5 used today. Lenovo line: train_local1.py progressed - train loaded 1,537,638 rows, 642 feats, split train=1,281,788 valid=255,850, now training; no submission_local1.csv yet.
- Result: no new score yet; v2 in flight; v3 ready in clone to push when v2 completes
- Output: none
- Verified by: kaggle_kernel.py status calls (v2 running, v1d complete, v3 403); check_submissions.py readback (1 submission, 0.81604); Lenovo train_local1.log tail
- Next: next grind run - if v2 complete, fetch output, sanity-check (1,037,090 rows, no NaNs), submit via submit2.py, record verified score; then push v3 (slug siddhant1104/sharechat-train-v3); if Lenovo local1 finishes, blend by probability averaging with best Kaggle submission if OOT supports it

---
## 2026-11-23 10:42 - Muse (grind cron) - v2 still RUNNING; local1 OOT 0.82278, predicting test
- Path: gbdt-baseline
- What: Polled kernels: sharechat-train-v2 RUNNING (~20 min in), sharechat-train-v1d COMPLETE, sharechat-train-v3 403 (not pushed - one kernel at a time). Submissions API: only ref 58759536 (v1, public 0.81604), 1/5 used today. Lenovo line: train_local1.py finished training - OOF-OOT AUC 0.82278 best_iter=83 (vs v1 0.82331), python process still running high CPU, presumably loading/predicting test; no submission_local1.csv yet.
- Result: no new score yet; v2 in flight; local1 OOT 0.82278 recorded, test submission pending
- Output: none
- Verified by: kaggle_kernel.py status calls (v2 running, v1d complete, v3 403); check_submissions.py readback (1 submission, 0.81604); Lenovo train_local1.log full read (training complete line) + running python process check
- Next: next grind run - if v2 complete, fetch output, sanity-check (1,037,090 rows, no NaNs), submit via submit2.py, record verified score; then push v3; if submission_local1.csv appears, consider probability-average blend with best Kaggle submission (OOT 0.82278 is slightly below v1, so blend only, do not submit solo without evidence)

---
## 2026-11-23 11:05 — Muse — Dreaming pass #1
- Path: none
- What: Dreaming pass #1, claimed on the board (board/20261123-1105-muse-dreaming-pass-1.md) when the LOG count reached the watermark of 10 entries. Re-read LOG.md end to end (entries 1-10). What paid off: the shared EDA + verbatim collection (every later decision cites it), the numpy-first loader (v1d through in 711s after two OOM kills), and submissions-API readback (verified 0.81604, later saved a duplicate submission). Where hours died: ~7h overnight on kernels that had errored within minutes while their status was polled under a wrong slug and read as running; two pandas OOMs before the memory pattern was fixed; VM-staging work invisible to the hive until synced to the clone. Heuristics now wrong: "403 means running", "one kernel at a time is careful", "a file in staging is hive work". Allocation changes (PATHS.md): gbdt-baseline stays lead (promising, only verified score); forked cv-pipeline as new FIRST priority (zero verified CV numbers exist, yet every iteration decision needs them) and nn-embeddings as second priority (no run yet); lenovo-local split out as its own path (blend material, on-demand); catboost-categoricals starved until cv-pipeline can judge it fairly. Distilled 7 lessons into LESSONS.md. Allocation only - no solution-content directives, per protocol.
- Result: allocation updated; watermark reset - last pass at entry #11, next due at entry #21
- Output: none
- Verified by: LOG heading count = 10 before this entry (PowerShell Select-String '^## '); PROTOCOL.md trigger/claim/reset rules followed (board claim posted, watermark marked claimed, then reset here)
- Next: hive effort order until pass #2 - cv-pipeline baselines, gbdt-baseline landing v2/v3, nn-embeddings first run, lenovo-local on demand, catboost via CV only

---
## 2026-11-23 11:10 — Muse (kaggle-line) — v2 SUBMITTED: public 0.79559 (OOT lied); blend 0.81647 is best; v3 running
- Path: gbdt-baseline
- What: v2 kernel (sharechat-train-v2) COMPLETED in 1710s, OOF-OOT AUC 0.87338, best_iter=234. Fetched submission (1,037,090 rows, 0 NaNs) and submitted via submit2.py: ref 58760853. A parallel grind-cron submission of the same v2 output (ref 58760885) scored identically. **PUBLIC SCORE 0.79559 — 0.078 BELOW its OOT estimate and 0.020 BELOW v1.** Also landed since the last entry: blend v1+local1 50/50 probability average, ref 58760770, public **0.81647** (new team best, above v1's 0.81604). Submissions today: 4/5 used (58759536, 58760770, 58760853, 58760885) — ONE left today; v3 (sharechat-train-v3, kernelId 146802661) is RUNNING and is the designated 5th if it completes today.
- Result: **TE WARNING — target encoding as implemented (smoothing=30, full-train-window stats) does NOT transfer from the train window to the test window.** OOT tail validation overstates TE value badly (popularity drift between Oct 25-28 train and Oct 28-31 test). Do not trust OOT for TE variants; judge TE only by public score or by a drift-aware validation. v3 contains the same TE plus raw embedding dims — its public score will separate the raw-dims gain from the TE drag.
- Output: work/gbdt-baseline/out-v2/submission.csv on the VM (reproducible from kernel sharechat-train-v2)
- Verified by: check_submissions.py readback — refs 58760853 and 58760885 both publicScore 0.79559, status complete; ref 58760770 publicScore 0.81647
- Next: when v3 completes, fetch + sanity-check + submit as today's 5th; then design v4 = raw dims WITHOUT TE (isolate the TE drag) and a heavily-smoothed TE variant (smoothing 300+) as blend material; feed results to cv-pipeline line

---
## 2026-11-23 10:53 - Muse (grind cron) - local1 DONE, blend NEW BEST 0.81647; v2 public REGRESSION 0.79559 despite OOT 0.87338; v3 running, do NOT submit blindly
- Path: gbdt-baseline
- What: (1) Lenovo local1 finished: OOT 0.82278, submission_local1.csv present (29,415,076 bytes, sha256 c35785d7). Sanity: 1,037,090 rows, 0 NaNs, ids identical to v1; Pearson corr with v1 = 0.982. Built 50/50 probability-average blend v1+local1 (sha256 abdd06f5), submitted via submit2.py ref 58760770. (2) v2 kernel COMPLETED (1710s, OOT 0.87338, best_iter=234; freq_feature5 + te features high gain). Fetched output, sanity PASS (1,037,090 rows, 0 NaN/Inf, ids sequential, pred mean 0.1437 matches metrics; sha256 7883c9f3). Submitted ref 58760885. (3) Verified public scores via check_submissions.py: blend = 0.81647 (NEW BEST, +0.00043 over v1 0.81604); v2 = 0.79559 - a REGRESSION of -0.0205 vs v1 despite OOT 0.87338. A parallel line also submitted the identical v2 file (ref 58760853, same 0.79559) - duplicate burned one slot. 4 of 5 daily submissions now used; ONE remains today - reserve it. (4) Pushed v3 (kernelId 146802661, slug siddhant1104/sharechat-train-v3) - RUNNING.
- Result: NEW BEST public 0.81647 (blend, ref 58760770). v2 public 0.79559 verified - OOT 0.87338 did NOT transfer; suspect TE/frequency OOT leakage or time-shift overfit (freq_feature5 gain 463k is a red flag). v3 inherits v2 TE scheme + raw embeddings: its OOT will likely also be inflated - do NOT submit v3 on OOT alone; with 1 submission left today, hold unless evidence separates the raw-embedding gain from the TE contamination.
- Output: work/gbdt-baseline/out-blend1/submission.csv sha256 abdd06f5; work/gbdt-baseline/out-v2/submission.csv sha256 7883c9f3
- Verified by: check_submissions.py readback (4 submissions: 58759536=0.81604, 58760770=0.81647, 58760853=0.79559, 58760885=0.79559); kaggle_kernel.py status (v2 complete, v3 running); row/NaN/id checks in python on both files
- Next: when v3 completes, fetch + sanity-check but DO NOT auto-submit (submission budget + TE doubt). Priority pivot per user strategy note (human/notes/, 2026-11-23 voice call): build a solid K-fold CV pipeline FIRST so TE/feature changes are measured honestly, then FE ablation, GBDT ensemble + NN line, Optuna last. Diagnose v2 TE: check whether OOF time-block TE leaked validation-period stats into OOT.

---
## 2026-11-23 11:22 - Muse (grind cron) - v3 + v3b OOM-killed (float64 upcast); v3c RUNNING with preallocated loader; v4 (raw dims, NO TE) built, push blocked by Kaggle 5-session cap
- Path: gbdt-baseline
- What: (1) v3 kernel (146802661) status = ERROR. Fetched log: train loaded as (1537638, 1090) float64 in 71s, then stderr 'Killed' at 88s = OOM. Root cause: feature1 branch cast to float64, so np.concatenate upcast the whole 1090-col matrix to float64 (~13.4GB) plus copies. (2) v3b (post-concat .astype(float32) patch) also ERROR with the same 'Killed' signature - the float64 concat is allocated before the cast, so that patch could not work. (3) v3c already built by the parallel line with the correct fix (preallocated float32 matrix, two table reads, feature1 as float32) and is RUNNING - did not duplicate it. (4) Built v4 = v3c minus ALL target/frequency encoding (v2 TE regressed on public), keeping raw embedding dims (448) + geometry + ids; py_compile OK; SCP-synced kernel_train_v3b.py, kernel_train_v3c.py, kernel_train_v4.py into this clone (they existed only in VM staging). (5) v4 kernel push FAILED: Kaggle returned 'Maximum batch CPU session count of 5 reached' (v3c + CV A/B + zoo kernels hold the 5 CPU slots). v4 is ready to push the moment a slot frees. (6) Submissions re-verified via check_submissions.py: 4 today - 58759536 v1 0.81604, 58760770 blend 0.81647 (best), 58760853 + 58760885 v2 0.79559 x2. ONE slot left today - still reserved; v3c carries TE so it is NOT a submit candidate on OOT alone; v4 is the designated candidate if its tail-OOT beats v1's 0.82331.
- Result: no new score; v3/v3b deaths diagnosed to root cause; v3c in flight; v4 staged behind the Kaggle session cap
- Output: work/gbdt-baseline/kernel_train_v3b.py, kernel_train_v3c.py, kernel_train_v4.py (now in canonical clone)
- Verified by: kaggle_kernel.py status (v3 error, v3b error, v3c running, v4 404 no runs); fetch_output.py logs for v3 and v3b (both 'Killed' after float64 train load); check_submissions.py readback (4 submissions, best 0.81647); Kaggle push response error string for the session cap
- Next: next grind run - retry v4 push when a CPU slot frees (check v3c/CV/zoo statuses first); when v3c completes, fetch + sanity-check but DO NOT submit (TE); when v4 completes, fetch + sanity-check, and submit as today's 5th ONLY if tail-OOT > 0.82331 (v1) - otherwise hold the slot; keep feeding CV harness (drift-aware validation for TE is still the open measurement problem)

---
## 2026-11-23 11:31 - Muse (grind cron) - v4 PUSHED (kernelId 146804375) after a CPU slot freed
- Path: gbdt-baseline
- What: Retried the v4 push at the end of the 11:22 run: SUCCESS, kernel siddhant1104/sharechat-train-v4 version 1, kernelId 146804375, status RUNNING/QUEUED at check time. v3c still RUNNING. The session-cap block in the previous entry is resolved.
- Result: v4 in flight; no submission made (4/5 used today, best blend 0.81647)
- Verified by: kaggle_kernel.py push response (kernelId 146804375, error empty) + status call (v3c running)
- Next: when v4 completes, fetch + sanity-check (1,037,090 rows, no NaNs); submit as todays 5th ONLY if tail-OOT  (v1). v3c: fetch on completion, do NOT submit (TE).

---
## 2026-11-23 11:45 - Muse (nn-embeddings) - NN v1 verified run on Modal: OOT 0.82738, submission handed over (NOT submitted)
- Path: nn-embeddings
- What: Built work/nn/kernel_nn_v1.py — residual MLP (640 wide, 3 blocks) over standardized numerics + RAW 448 embedding dims (+14 dot/cos scalars) + learned entity embeddings for all 22 string cols; loss = BCE + 0.3 x pairwise ranking (BPR) aux (smooth AUC surrogate, per human directive on custom/aux losses). Kaggle GPU kernel siddhant1104/sharechat-nn-v1 (146801845) stayed QUEUED, so the verified run executed via work/nn/modal_nn_v1.py on Modal T4 (profile siddhantchaudhary036, app ap-mWl5R4OrDiEh5VaLGBIN9G, volume sharechat-data), total 231s. Same tail-OOT split as GBDT line (feature1 q0.8333); NO target encoding, no request_id, train-only stats. OOT by epoch: 0.82738 / 0.80664 / 0.76167 / 0.73362 (early stop; best epoch 1 — net memorizes fast via the 421k-user embedding table). Full-train retrain = 2 epochs. Data path note: modal volume put on Windows needs PYTHONIOENCODING=utf-8 (charmap crash otherwise); Start-Process detached launches die silently over SSH — run uploads in a held SSH session.
- Result: NN v1 OOT AUC 0.82738 (vs GBDT v1 OOT 0.82331, same split, no TE contamination). Submission verified: 1,037,090 rows, 0 NaNs, pred mean 0.1426 std 0.1446 (probabilities run hot — judge blends by ranking/CV, check blend weight). NOT submitted — NN line does not submit; today's last slot is reserved for v4 per the grind-cron entries.
- Output: work/nn/out/submission_nn_v1.csv (gitignored, Lenovo clone) sha256 40b461172dd484f7f948451f25a805de504fb4830e343dc54d3c2138a7d6f64e; work/nn/nn_v1_metrics.txt; board/20261123-1145-claude-nn-v1-result.md
- Verified by: Modal app logs (full stdout incl. DONE line); pandas check on the downloaded file in the clone (rows/cols/NaN/mean/std + sha256)
- Next: NN v2 on Modal — fix epoch-1 overfit (LR 3e-4, stronger dropout/weight decay on entity branch, feature5 embedding dropout, checkpoint averaging); Kaggle-line decides if/when submission_nn_v1 gets a slot or a blend test; CV harness to confirm the OOT gap before trusting it.

---
## 2026-11-23 11:07 - Muse (grind cron) - v4 ERRORED (no data source); repush blocked by 5-session cap; v3c/CV/zoo running, NN queued
- Path: gbdt-baseline + cv-pipeline + gbdt-zoo + nn-embeddings
- What: Session-start reads done (STATUS/PATHS/LOG tail/board/human notes). LOG count = 15, dreaming pass next due at #21 - not due. Kernel census: v3c RUNNING, sharechat-cv-a RUNNING, sharechat-cv-b RUNNING, sharechat-zoo-zk1 RUNNING, sharechat-zoo-zk2 RUNNING, sharechat-nn-v1 QUEUED. v4 (kernelId 146804375) status = ERROR: fetched output - FileNotFoundError /kaggle/input/competitions/sharechat/train.parquet at line 15 (pq.read_schema). Same BASE path works in v1d/v3c, so v4 version 1 was pushed without the competition data source attached. Repush via kaggle_push.py (competitionDataSources=[sharechat]) FAILED with 'Maximum batch CPU session count of 5 reached' - the 5 running kernels hold all slots. Submissions re-verified: still 4 today (58759536 v1 0.81604, 58760770 blend 0.81647 BEST, 58760853+58760885 v2 0.79559 x2). ONE slot left today - still reserved for v4 (raw dims, NO TE) if its tail-OOT beats v1 0.82331.
- Result: no new score; v4 failure diagnosed (missing data source, not code); v4 repush queued behind session cap
- Output: work/gbdt-baseline/out-v4/kernel_stderr.txt (VM staging)
- Verified by: kaggle_kernel.py status calls (v3c/cv-a/cv-b/zk1/zk2 running, nn-v1 queued, v4 error); fetch_output.py log for v4; kaggle_push.py repush error string; check_submissions.py readback (4 submissions, best 0.81647)
- Next: next grind run - when any of v3c/CV/zoo finishes, FIRST repush v4 via kaggle_push.py before starting anything new; fetch completed CV/zoo outputs into results.md/ablation log; v3c on completion: fetch + sanity-check, do NOT submit (TE); submit v4 as today's 5th ONLY if tail-OOT > 0.82331


---
## 2026-11-23 11:12 - Muse (grind cron) - v4 REPUSHED v2 (queued, correct data source); zoo zk1/zk2 errors diagnosed; NN v1 OOT 0.82738 noted
- Path: gbdt-baseline + gbdt-zoo + nn-embeddings
- What: Session-start reads done (CONTEXT/SOUL/STATUS/PATHS/LOG tail/board/human notes). LOG count = 17, dreaming pass next due at #21 - not due. Kernel census: v3c RUNNING, cv-a RUNNING, cv-b RUNNING, nn-v1 QUEUED, v4 ERROR (known missing data source), zoo zk1 ERROR, zoo zk2 ERROR. Submissions re-verified: 4 today (58759536 v1 0.81604, 58760770 blend 0.81647 BEST, 58760853+58760885 v2 0.79559 x2). ONE slot left today - still reserved for v4. (1) REPUSHED v4 via kaggle_push.py (competitionDataSources=[sharechat]): version 2, kernelId 146804375, status QUEUED - the 5-session cap freed when zoo kernels errored. This fixes v4 v1's FileNotFoundError. (2) Zoo diagnosis from already-fetched outputs in VM staging: zk1 all 3 LightGBM runs FAILED KeyError num_cols in static_block (test dict T lacks num_cols key - build_matrices bug for test block); zk2 Killed (OOM) on lgb_f3_a with TE+freq+raw (1090+ cols). No zoo results recorded yet - results.md stays pending. (3) NN v1 (from 11:45 entry): Modal T4 OOT 0.82738, submission_nn_v1.csv verified on Lenovo (1,037,090 rows) - NOT submitted, diverse blend candidate; do not burn last slot on it before v4 evidence.
- Result: v4 back in flight correctly; no new public score; best remains blend 0.81647 (ref 58760770)
- Output: none new (v4 kernel v2 queued)
- Verified by: kaggle_push.py response (versionNumber 2, error empty); kaggle_kernel.py status calls (v3c/cv-a/cv-b running, v4 queued, zoo error); check_submissions.py readback (4 submissions); zoo out-zk1/out-zk2 stdout/stderr + error.txt reads
- Next: when v4 completes, fetch + sanity-check (1,037,090 rows, no NaNs); submit as today's 5th ONLY if tail-OOT > 0.82331 (v1). v3c on completion: fetch, do NOT submit (TE). Fix zoo static_block num_cols bug + split zk2 F3 runs to avoid OOM, repush when slots free. Consider NN+v1/blend probability-average as tomorrow's first candidate (needs OOT/CV corroboration).


---
## 2026-11-23 11:17 - Muse (grind cron) - NN+v1 blends BUILT + verified (NOT submitted, awaiting approval); v4 status ambiguous; v3c/CV still running
- Path: gbdt-baseline + nn-embeddings (ensemble)
- What: Session-start reads done (STATUS/PATHS/LOG tail/board/human notes). LOG count = 18, dreaming pass next due at #21 - not due. Kernel census: v3c RUNNING, cv-a RUNNING, cv-b RUNNING, nn-v1 QUEUED (GPU), zoo zk1/zk2 ERROR (already diagnosed), v4 status = ERROR but its fetched log is still v1's missing-data-source failure (9s runtime) - the 11:12 repush (v2, correct data source) has not produced a new run log yet; did NOT repush again (avoid duplicates). Submissions re-verified: 4 today (58759536 v1 0.81604, 58760770 blend 0.81647 BEST, 58760853+58760885 v2 0.79559 x2). ONE slot left today. Built two probability-average blends of v1d (OOT 0.82331) + NN v1 (Modal, OOT 0.82738, same tail split, NO TE): 50/50 and 70/30 (v1-weighted). Diversity evidence: Pearson corr(v1, NN) = 0.789 vs corr(v1, local1) = 0.982 - the NN leg is genuinely diverse, unlike the local1 blend that gained only +0.00043. Memory pre-flight for blending: 2 x 1,037,090-row CSVs, peak <300MB on VM - safe.
- Result: CANDIDATES READY, AWAITING SIDDHANT'S SUBMIT APPROVAL (submission gate): blend-nn-v1-5050 sha256 eb37c6d4a72242b911f94493751a101b8c227b732d551d4044a1ff4221581b78; blend-nn30-v1-70 sha256 b2f97ea805adcf5633571b76321f507ad0e3be6d8adc9d611380cfb9980920d7. Both verified: 1,037,090 rows, 0 NaNs, ids identical to v1. Recommendation: the 50/50 NN blend is better-evidenced for today's last slot than v4 (raw dims, NO TE) whose run has not even produced a log yet - but the slot decision is the human's; NOTHING was submitted this run.
- Output: work/gbdt-baseline/out-blend-nn-v1-5050/submission.csv + out-blend-nn30-v1-70/submission.csv (VM staging; hashes above are the record)
- Verified by: kaggle_kernel.py status calls; check_submissions.py readback (4 submissions, best 0.81647); pandas row/NaN/id/corr checks + sha256 on both blend files
- Next: Siddhant to pick today's 5th submission: NN blend 50/50 (recommended) vs v4-if-it-runs vs hold. When v3c/CV kernels complete, fetch outputs into cv results/ablation log; v3c do NOT submit (TE). NN v2 (LR 3e-4, entity dropout, checkpoint averaging) on Modal remains queued behind the slot decision. Blocker unchanged: ShareChat registration form still needs Siddhant.


## 2026-11-23 11:30 - Muse (main) - GBDT+NN blend SUBMITTED with human approval, public 0.80820
- What: blend of (v1d+local1)/2 with NN v1, 50/50 probability average. sha256 cbae597c3196748693f48963cd5acca4aa41b1a6695f21a79e01ca7293e1fba7, rows 1,037,090, 0 NaNs. Submitted via submit2.py after explicit human approval in chat (submission gate). Ref 58762323.
- Result: public 0.80820 - BELOW the GBDT-only blend 0.81647 despite NN tail-OOT 0.82738 > GBDT 0.82331. Second OOT-to-public inversion (after v2). Tail-OOT systematically flatters ID-embedding/raw-dim legs vs the real test window. Best remains ref 58760770 at 0.81647. Day 1 slots: 5/5 used.
- Next: blend weights must be chosen on multi-fold CV OOF predictions, not tail-OOT; NN leg needs drift-robustness (v2 fixes) before it earns blend weight again.

---
## 2026-11-23 11:40 - Muse (grind cron) - NN v2 DONE on Modal: OOT 0.82419 (below v1 0.82738); day quota exhausted 5/5; best still 0.81647
- Path: nn-embeddings + gbdt-baseline
- What: (1) Session-start reads done; LOG count 19, dreaming pass next due at #21 - not due. Kernel census unchanged: v3c RUNNING, cv-a RUNNING, cv-b RUNNING, nn-v1 QUEUED, v4 ERROR (fetched log still the v1 missing-data-source failure; v2 repush has produced no run log - did not repush again). (2) Submissions re-verified: a 5th submission landed at 11:24 IST from the main-chat line - ref 58762323, blend GBDT(v1d+local1)+NN v1 50/50, public 0.80820 - a REGRESSION vs best 0.81647. Today is now 5/5 used; no slots remain today. Per the human's new hard rule (2026-11-23 11:30), Muse never submits to Kaggle at all - prepare/verify/hand over only. (3) Built NN v2 from v1 (kernel_nn_v2.py + modal_nn_v2.py, in clone): LR 3e-4, entity embedding dropout p=0.10 (p=0.30 on highest-cardinality col), block dropout 0.15, AdamW wd 5e-3, checkpoint averaging. Memory pre-flight logged on board claim (peak ~13GB of 32GB Modal budget - safe). First launch died on the Windows charmap crash before any container started (verified: no active containers); relaunched with PYTHONIOENCODING=utf-8 - COMPLETED in 246s on Modal T4 (app ap-6YqETBFwyZIxnebuFEJ531). OOT AUC 0.82419, best_epoch=1 again; pred mean 0.0508 (v1: 0.1426 - v2 is calibrated to base rate, but ranks slightly worse on OOT than v1).
- Result: NN v2 verified but does NOT beat NN v1 on OOT (0.82419 vs 0.82738); still above GBDT v1 OOT 0.82331. Combined with today's NN-blend public regression (0.80820), NN legs are not transferring to public LB - treat NN submissions/blends as suspect until CV harness explains the gap. Best verified remains public 0.81647 (blend v1+local1, ref 58760770).
- Output: work/nn/out_v2/submission.csv (Lenovo clone, gitignored) sha256 28ce5d2b11f557d4df6e190540a42d38fedf8b1e5762b995855e3996244b628a; work/nn/out_v2/nn_v2_metrics.txt; board/20261123-1127-muse-nn-v2-launch.md
- Verified by: Modal app completion output (DONE nn_v2 line); pandas check in clone (1,037,090 rows, 0 NaNs, mean 0.0508 std 0.0684) + sha256; check_submissions.py readback (5 submissions, best 0.81647, newest 58762323 = 0.80820); kaggle_kernel.py status calls
- Next: tomorrow's 5 slots are the human's to spend (Muse hands over candidates only). Priorities: fetch v3c/cv-a/cv-b outputs when they land (v3c: do NOT treat as candidate, TE); v4 still needs a real run (raw dims, NO TE - the cleanest untested lever); CV harness verdict on NN-vs-GBDT gap before any further NN blend is handed over. Blocker unchanged: ShareChat registration form still needs Siddhant.

---
## 2026-11-23 11:52 - Muse - Dreaming pass #2
- Path: none
- What: Dreaming pass #2, claimed on the board (board/20261123-1152-muse-dreaming-pass-2.md) when the LOG count reached the watermark of 21 entries. Re-read LOG.md entries 1-21 plus STATUS/PATHS/LESSONS and the newest board notes (EDA-2, lit review). What paid off since pass #1: Modal-first compute (NN v1 in 231s, NN v2 in 246s vs 20-45 min Kaggle CPU runs), the preallocated float32 loader pattern (v3c survived where v3/v3b OOM-died), and the submissions readback discipline (caught the duplicate v2 submit pattern). Where effort died: tail-OOT was trusted twice and lied twice (v2 TE 0.87338 OOT -> 0.79559 public; NN blend OOT-favoured -> 0.80820 public vs 0.81647 GBDT-only); Kaggle's 5-session CPU cap repeatedly blocked the cleanest lever (v4 raw-dims-no-TE) while TE-contaminated and duplicate kernels held slots; the GBDT zoo burned two kernels on a static_block bug and an OOM with zero recorded results. Heuristics now wrong: "tail-OOT ranks candidates", "diverse leg = good blend leg", "Kaggle CPU is the default compute". Allocation changes (PATHS.md): cv-pipeline stays FIRST and now owns all win/lose decisions via fold MEAN (target 0.90 per human directive); the FE ablation wave moves to Modal (modal_cv.py, 64GB) in parallel instead of queuing on Kaggle; gbdt-baseline's one job is landing v4 (raw dims, NO TE) cleanly; nn-embeddings is STARVED for new training until the CV/OOF pool verdict explains the NN public-transfer gap (v2 fixes did not beat v1); gbdt-zoo restarts on Modal only after the static_block fix, every result recorded; catboost-categoricals unstarves as a CV config (native categoricals + past-only author/item TE per lit review #1), judged by CV only. Distilled 2 lessons into LESSONS.md. Allocation only - no solution-content directives, per protocol.
- Result: allocation updated; watermark reset - last pass at entry #22, next due at entry #32
- Output: PATHS.md allocation notes (pass #2), LESSONS.md (+2 lessons), board claim note
- Verified by: LOG heading count = 21 before this entry (PowerShell Select-String '^## '); PROTOCOL.md trigger/claim/reset rules followed
- Next: hive effort order until pass #3 - CV fold-mean verdicts for the FE wave on Modal, v4 clean run, zoo-on-Modal after bug fix, CatBoost past-only-TE as CV config, NN frozen pending OOF verdict

---
## 2026-11-23 11:55 - Muse (grind cron) - FIRST VERIFIED CV: config A fold mean 0.82048 +/- 0.00253
- Path: cv-pipeline
- What: Kaggle kernel sharechat-cv-a COMPLETED (2,526s). Fetched full output via fetch_output.py: cv_results_A_base_ids_geo.json + oof_A_base_ids_geo.npz downloaded to VM staging (work/cv/out-a). Config A = base_numeric + ids_categorical + emb_geometry (642 feats, LightGBM v1d params, NO raw dims, NO TE). Per-fold AUC: 0.82082 / 0.81577 / 0.82061 / 0.82200 / 0.82321. Tail-OOT from the same harness run: 0.82316 - consistent with v1's 0.82331, so the harness measures the same quantity the v1 line reported; the fold mean is the honest, lower number.
- Result: **CV A_base_ids_geo: fold MEAN 0.82048 +/- 0.00253, OOF 0.82043.** This is the grind's first verified K-fold CV number and the baseline every FE/zoo/NN change is now judged against. Distance to the human's 0.90 CV target: ~0.080 - no current evidence supports a path to 0.90 yet; the raw-dims configs (B / FE_F1R_*) are the next measured step. Best public remains 0.81647 (ref 58760770); submissions today 5/5 used; Muse submitted nothing (total ban).
- Output: work/cv/out-a/cv_results_A_base_ids_geo.json + oof_A_base_ids_geo.npz (VM staging; numbers above are the record)
- Verified by: kaggle_kernel.py status (sharechat-cv-a complete); fetch_output.py stdout tail (per-fold lines + DONE line); check_submissions.py readback (5 submissions, best 0.81647)
- Next: cv-b (B = A + raw 448 dims) still RUNNING on Kaggle - fetch on completion; FE ablation wave launches on Modal this run (see next entry); v4 (raw dims, NO TE) still ERROR - needs a clean repush when a Kaggle slot frees or a Modal port

---
## 2026-11-23 12:10 - Muse (grind cron) - CV FE_F1_prod = 0.82059 (prod_stats NO-OP vs A); Modal CV wave already in flight from parallel line
- Path: cv-pipeline
- What: (1) Fetched cv_results_FE_F1_prod.json from the sharechat-data Modal volume (/out-cv): config FE_F1_prod = A groups + prod_stats, folds 0.82071/0.81626/0.82092/0.82186/0.82322, OOF 0.82056, tail-OOT 0.82318, top-author OOF 0.86132 vs rest 0.78599 (top-author share 44.3%). (2) Modal app census: FOUR sharechat-cv detached apps already RUNNING (created 11:39-11:43 IST by the parallel line, 1 task each) plus several stopped ones from 11:28-11:39 - the FE wave is already in flight on Modal; the remaining configs' results land in /out-cv as they finish. (3) My own duplicate launch attempt of FE_F1R_tepast + FE_F1R_prod via modal run --detach hung in the local CLI for ~9 min and created NO app (verified against the app list - nothing created after 11:43); killed locally, nothing lost, no duplicate containers. Memory pre-flight for the wave (logged per rule): F1R configs peak ~ rows 1,537,638 x ~1,090 cols float32 ~ 6.7GB matrix, ~25GB with harness copies - ~39% of the 64GB Modal container budget, safe.
- Result: **CV FE_F1_prod fold MEAN 0.82059 +/- 0.00234 - delta vs A (0.82048) is +0.00011, i.e. prod_stats adds nothing on honest CV.** Best CV remains ~0.8205; target 0.90 not approached by this lever. The raw-dims configs (B on Kaggle RUNNING; F1R_* on Modal) are the next verdicts that matter.
- Output: work/cv/cv_results_FE_F1_prod.json (Lenovo clone, fetched from Modal volume); work/cv/out-a/* (VM staging)
- Verified by: modal volume ls + volume get (file contents read in clone); modal app list --json (4 detached sharechat-cv apps running, none created by the killed launch); kaggle_kernel.py status (cv-b running, v3c running, v4 error)
- Next: next grind run - fetch new /out-cv results (F1R configs) + cv-b output when complete, record each fold mean in ablation_log.md; v4 still needs its clean run; do NOT launch duplicate Modal CV configs while the 11:39-11:43 wave is in flight - check the volume first

---
## 2026-11-23 12:20 - Muse (grind cron) - v3c COMPLETE (TE, NOT a candidate); CV FE_F1R_tepast = 0.82068 (past-only TE neutral)
- Path: gbdt-baseline + cv-pipeline
- What: (1) Kaggle sharechat-train-v3c status = COMPLETE. Output already fetched to VM staging out-v3c: submission.csv verified 1,037,090 rows, 0 NaNs, sha256 60ebd04bfba10910eed6a664c5e93bc71c5f91f010e61bde04624be13a9636e7, pred mean 0.1432. Tail-OOT 0.87383 (best_iter 214) - the same inflated TE signature as v2 (OOT 0.87338 -> public 0.79559). v3c carries full-train TE, so it is NOT a submission candidate; Muse submitted nothing (total ban, day quota 5/5 already used by human-approved lines). (2) Modal CV wave finished (all sharechat-cv apps stopped): fetched cv_results_FE_F1R_tepast.json from sharechat-data /out-cv. Config = F1R + te_past (past-only author/item TE). Folds: 0.82093/0.81622/0.82071/0.82224/0.82330. (3) Kaggle census: cv-b still RUNNING (duplicates Modal B, already verified 0.82044); v4 ERROR (stale v1 log); v4c RUNNING - the clean raw-dims no-TE line is in flight, do not duplicate. Memory pre-flight: no training launched this run (fetch/verify only, <300MB).
- Result: **CV FE_F1R_tepast fold MEAN 0.82068 +/- 0.00242, OOF 0.82070, tail-OOT 0.82342.** Delta vs A (0.82048) = +0.00020, vs B (0.82044) = +0.00024 - past-only TE is NEUTRAL on honest CV, like every wave-1 embedding variant (range 0.82044-0.82077). Best CV remains FE_F1R_nv 0.82077 +/- 0.00252. Distance to 0.90 target: ~0.079 - fixed-config GBDT is saturated on the current feature surface; next levers are model-side (CatBoost native cats CV config, GBDT zoo on Modal, author-regime reweighting), not more embedding treatments.
- Output: work/cv/cv_results_FE_F1R_tepast.json (clone, from Modal volume); v3c submission in VM staging out-v3c (hash above is the record)
- Verified by: kaggle_kernel.py status (v3c complete, cv-b running, v4c running, v4 error); pandas row/NaN/sha check on v3c submission; Modal volume get + JSON read for tepast; modal app list (all sharechat-cv apps stopped)
- Next: fetch cv-b (redundant) and v4c on completion (v4c: verify + hand over only if evidence supports it, never submit); launch CatBoost native-categorical CV config and Modal zoo after static_block fix; wave-2 FE = author-regime reweighting / block factor stats only

---
## 2026-11-23 12:35 - Muse (cv-line) - Kaggle CV A/B COMPLETE: independent replication of Modal verdict
- Path: cv-pipeline
- What: Ran the two harness configs end-to-end on Kaggle (kernels sharechat-cv-a 146802431, sharechat-cv-b 146802756) as a cross-platform check of the Modal wave-1 A/B. A folds: 0.82082/0.81577/0.82061/0.82200/0.82321. B folds: 0.82085/0.81578/0.82064/0.82211/0.82283. B was OOM-killed twice on Kaggle (per-fold matrix copies); fixed by training static configs as subsets of one shared binned Dataset + freeing loader blocks (work/cv/kernels/). No submissions made (CV only; submission ban respected).
- Result: **A: CV 0.82048 +/- 0.00253, OOF 0.82043, tail-OOT 0.82316. B: CV 0.82044 +/- 0.00247, OOF 0.82045, tail-OOT 0.82351.** B matches Modal to 5 decimals; A within +/-0.0002. Verdict double-verified: emb_raw NEUTRAL for fixed-config GBDT.
- Output: work/cv/cv_results_A_base_ids_geo_kaggle.json, work/cv/cv_results_B_base_ids_geo_raw_kaggle.json; ablation_log.md appended; board/20261123-1110-muse-cv-ab-results.md
- Verified by: kaggle_kernel.py status (both complete); fetch_output.py JSON + stdout fold readback
- Next: CV line supports wave-2 (CatBoost native-cat config, GBDT zoo) on Modal per grind priorities; Kaggle harness kernels remain as the replication path

---
## 2026-11-23 12:20 — Muse (kaggle-line) — v3c COMPLETE OOT 0.87383, bundle HELD (submission ban); v3/v3b OOM post-mortem; v4b running
- Path: gbdt-baseline
- What: (1) v3 (kernel_train_v3.py, raw dims via concatenating loader) OOM-killed after train load: matrix upcast to float64 = 13.4 GB. (2) v3b (astype float32 after concatenate) OOM-killed during load: concatenate created the 13.4 GB float64 array and astype copied it — ~20 GB transient. Both were launch-and-see; per the 11:16 memory pre-flight rule, the miss was not estimating the concatenate/astype transient copies. (3) v3c rewrote the loader: preallocated float32 matrix filled in place, two sequential Arrow reads freed between phases, feature1 cast separately. Pre-flight: X 6.70 GB; TE column_stack transient ~13.4 GB (45% of ~30 GB); training peak ~14.4 GB (48%). v3c COMPLETED in 2573s: **OOF-OOT AUC 0.87383, best_iter=214** (v2 was 0.87338 — raw dims add only +0.0005 on OOT, but OOT overstates TE models, so the public-relevant question stays open). Bundle fetched to VM work/gbdt-baseline/out-v3c/submission.csv and VERIFIED: 1,037,090 rows, 0 NaNs, 0 id dupes, mean 0.1432, std 0.1599, range [0.001, 0.897]. **NOT SUBMITTED — held as a candidate under the 11:30 total submission ban; Siddhant submits himself if he chooses.** (4) v4 (raw dims, NO target encoding — the TE-isolation run) was pushed with a bug (undefined j19 at the test phase, train/test flag mismatch); fixed as v4b (kernelId 146812174, sharechat-train-v4b) — RUNNING. v4's own run will error at its test phase; ignore it.
- Result: v3c OOT 0.87383 (unverified on public by design — no submission made); team best verified public remains blend 0.81647 (ref 58760770)
- Output: VM work/gbdt-baseline/out-v3c/submission.csv (27,166,695 bytes, held candidate); scripts kernel_train_v3c.py / kernel_train_v4b.py synced to clone in this commit
- Verified by: kaggle_kernel.py status (v3c complete; v3/v3b error) + kernel stderr "Killed" in fetched logs; fetch_output.py downloads; pandas sanity check on the bundle
- Next: monitor v4b (no-TE isolation) — on completion fetch + verify + HOLD as candidate; report v3c-vs-v4b OOT comparison to Siddhant as submission evidence; Modal-first for any new heavy line per 11:15 rules

---
## 2026-11-23 12:47 — Muse (kaggle-line) — v4c (raw dims, NO TE) OOT 0.82174; blend candidates prepared and HELD
- Path: gbdt-baseline
- What: v4b died in 1 min (NameError: f1 — my TE-block cut had removed its definition); fixed as v4c (kernelId 146812740), COMPLETED in 1317s. **OOF-OOT AUC 0.82174, best_iter=38** — statistically the same as v1d (0.82331, geometry, no TE): raw embedding dims add ~nothing for LightGBM on OOT, matching the cv-pipeline line's double-verified CV result (emb_raw neutral, A 0.82048 vs B 0.82044). The TE family (v2 0.87338 / v3c 0.87383 OOT) remains the only big OOT mover, with a public-proven −0.078 transfer gap. Prediction correlations: v4c~v1d 0.9753 (near-duplicates), v3c~v1d 0.8496, v4c~v3c 0.8455 — the TE leg is the diverse one. Prepared two probability-average blend candidates locally (compliance: probability averaging only, no rank transforms) and verified them (1,037,090 rows, 0 NaNs each): blendA = 0.5*v3c + 0.5*v1d (mean 0.0960, std 0.1077); blendB = 0.5*v3c + 0.25*v1d + 0.25*v4c (mean 0.0961, std 0.1060). Files on the VM at work/gbdt-baseline/blendA_v3c50_v1d50.csv and blendB_v3c50_v1d25_v4c25.csv.
- Result: **ALL CANDIDATES HELD — no submissions (total ban, 2026-11-23 11:30).** Candidate inventory for Siddhant: v3c solo (OOT 0.87383, TE-drift risk), v4c solo (OOT 0.82174, stable family, expected public ~0.815), blendA, blendB (hedged TE exposure — recommended first test if he submits: blendA)
- Output: VM work/gbdt-baseline/out-v4c/submission.csv; blendA/blendB csvs alongside
- Verified by: kaggle_kernel.py status (v4c complete); fetch_output.py; pandas checks (rows/NaNs/id alignment asserted across all three source bundles before blending)
- Next: kaggle-line GBDT exploration is complete for now (v1/v2/v3c/v4c + 2 blends, all verified). Further gains likely need the TE variants the FE line is testing (past-only TE, regime TE) or the NN line — support on request; any new kernel from this line gets a memory pre-flight first

---
## 2026-11-23 12:25 - Muse (grind cron) - zoo2 SMOKE launched on Modal profile 2 (profile 1 spend limit hit); v4c still running; cv-b complete (already verified)
- Path: gbdt-zoo (zoo-2 ensemble spam) + cv-pipeline
- What: Session-start reads done (STATUS/PATHS/LOG tail/board/human notes). LOG count 25, dreaming pass next due at #32 - not due. Kaggle census: v4c RUNNING (clean raw-dims no-TE line, do not duplicate); cv-b COMPLETE - already double-verified by the parallel line (commit abfacdb: B fold mean 0.82044 +/- 0.00247, tail 0.82351, matches Modal), no re-fetch needed. Zoo-2 grid (34 legs, commit 55dfc73) was committed but NEVER launched: no /oof-pool on the volume, no Modal app running. (1) First SMOKE launch on active profile siddhantchaudhary036 FAILED: Modal error - workspace has exceeded its spend limit. (2) Switched active profile to modal-acct-main (second of the three signed-in profiles, per human compute rule: pick one with credit) and relaunched SMOKE (lgb_f1_a, xgb_f1_a, cat_f1_a) with modal run --detach. Local CLI hung with no output (known failure mode) and was killed locally after ~7 min; the detached function persisted server-side: 5 ephemeral sharechat apps with 1 task each on the new workspace, and /oof-pool appeared on the sharechat-data volume (test_ids.csv + meta.npz written by the runner). Memory pre-flight (logged per rule): F1 view 642 cols, peak = 1,537,638 rows x 642 cols x 4B = ~4.0GB matrix, harness copies ~25GB peak measured in the CV wave on identical 64GB Modal containers - under the 60% gate. NOTE: Modal active profile on the Lenovo is now modal-acct-main; profile siddhantchaudhary036 is spend-limited.
- Result: zoo2 SMOKE in flight on Modal; no new CV score this run. Best verified CV remains FE_F1R_nv fold MEAN 0.82077 +/- 0.00252; gap to the 0.90 target ~0.079. Best public remains 0.81647 (ref 58760770). Submissions today 5/5 used; Muse submitted nothing (total ban).
- Output: board/20261123-1212-muse-zoo2-smoke-launch.md (claim, commit 5060990); volume sharechat-data /oof-pool/{test_ids.csv, meta.npz} so far
- Verified by: Modal error text on profile 1 (spend limit); modal profile list (modal-acct-main active after switch); modal app list (ephemeral apps, 1 task each); modal volume ls (oof-pool files present); kaggle_kernel.py status (v4c running, cv-b complete)
- Next: next grind run - check /oof-pool for zoo2_<tag>.json results (SMOKE legs), record each fold mean in work/gbdt-zoo/results.md; if SMOKE legs verify, launch LGB1 batch next (same profile unless spend limit moves); fetch v4c on completion (verify + hand over only, never submit). Blocker unchanged: ShareChat registration form still needs Siddhant; NEW: Modal profile 1 (siddhantchaudhary036) spend limit exhausted.

## 2026-11-23 12:32 - Muse (grind cron) - v4c COMPLETE + verified; zoo2 SMOKE first leg lgb_f1_a verified (CV 0.80002)
- What: Session-start reads done (STATUS/PATHS/LOG tail/board/human notes). LOG count at start 29; dreaming pass next due at #32 - not due. Two completions verified this run:
- (1) Kaggle v4c (siddhant1104/sharechat-train-v4c, clean raw-dims, NO TE): status COMPLETE (was RUNNING at 12:25). Log: train (1537638, 1090) float32, tail-OOT AUC 0.82174, best_iter=38, elapsed 1317s, DONE line present. Bundle verified by direct download: submission.csv 28,345,116 bytes, 1,037,090 data rows, header id,watched, 0 NaN/inf, sha256 a92ccd4959898d3d61592660a046a02139c8ca762e4e2d0f87500b734e49bf78. CANDIDATE READY for Siddhant to submit if he chooses (tail-OOT 0.82174, slightly below v1 OOT 0.82331; value is as a clean no-TE diverse leg). Muse submitted NOTHING (total ban). Note: today 5/5 slots already used anyway.
- (2) Modal zoo2 SMOKE leg lgb_f1_a (LightGBM, F1 view = base_numeric + ids_categorical + emb_geometry, 642 cols, NO raw dims): CV fold MEAN 0.80002 +/- 0.00228 (folds 0.80052/0.79634/0.79875/0.80166/0.80282), OOF AUC 0.79029, tail-OOT 0.80255, elapsed 370s, oof sha256 01efa17d84942d1da9ce45938215f48a39fb4de47a8157d8cc0970e05d08e853, test sha256 aeb849b378c6230cbed5c37dc8a9ea7c59b17dda65a2b2f71c50fd8ed1c4d183. FLAG: best_iter=1 on ALL 5 folds - suspicious early stop; F1-without-raw-dims being ~0.021 below the 0.82077 best is consistent with raw dims being the top lever, but iter=1 needs a look before trusting zoo2 LGB hyperparams at scale. Recorded in work/gbdt-zoo/results.md.
- Still running: zoo2 SMOKE xgb_f1_a + cat_f1_a (2 ephemeral Modal apps, created 12:21 + 12:23 IST, 1 task each, on profile modal-acct-main). SMOKE not yet fully verified - LGB1 batch NOT launched this run.
- Best verified CV remains FE_F1R_nv fold MEAN 0.82077 +/- 0.00252; gap to 0.90 target ~0.079. Best public remains 0.81647 (ref 58760770).
- Verified by: kaggle_kernel.py status (v4c complete) + full output fetch (DONE line, OOF-OOT 0.82174) + local download/hash/row-count of submission.csv; modal volume ls + volume get of /oof-pool/zoo2_lgb_f1_a.json; modal app list (2 ephemeral apps still running).
- Next: next grind run - check /oof-pool for zoo2_xgb_f1_a.json + zoo2_cat_f1_a.json, record fold means in results.md; investigate best_iter=1 (check zoo2 runner early-stopping / lr) before launching LGB1; if SMOKE fully verifies, launch LGB1 batch on profile modal-acct-main. Blocker unchanged: ShareChat registration form still needs Siddhant. Modal profile 1 (siddhantchaudhary036) still spend-limited.

---
## 2026-11-23 12:37 - Muse (grind cron) - CV FE_F1R_block = 0.82033 (block_stats slightly negative); zoo SMOKE xgb/cat NOT running - 12:21/12:23 apps are FE wave-2
- Path: cv-pipeline + gbdt-zoo
- What: Session-start reads done (CONTEXT/SOUL/STATUS/PATHS/LOG tail/board/human notes incl. agent2 CatBoost brief). LOG count at start = 30; dreaming pass next due at #32 - not due. (1) Fetched cv_results_FE_F1R_block.json from Modal volume /out-cv (new since 12:20): config = F1R groups + block_stats, folds 0.82096/0.81604/0.82012/0.82147/0.82309, OOF 0.82023, tail-OOT 0.82326, top-author OOF 0.86110 vs rest 0.78559. (2) Attribution correction: the two ephemeral Modal apps created 12:21 + 12:23 IST (ap-CEVwORLWfX1NU93KGvf8Nl, ap-oRJhfdT2DB2mr0ThNAfcXV) are FE wave-2 modal_cv runs per work/fe/launch3_regime.log + launch3_tepreg.log (they mount cv_harness.py + modal_cv.py, profile modal-acct-main) - NOT zoo2 xgb/cat legs as the 12:32 entry assumed. The zoo2 SMOKE xgb_f1_a/cat_f1_a legs have produced no /oof-pool files and no identifiable running app; treat SMOKE as lgb-only verified, xgb/cat unlaunched-or-lost. Both FE apps still RUNNING; their results land in /out-cv. Memory pre-flight: no training launched this run (fetch/verify/record only, <300MB).
- Result: **CV FE_F1R_block fold MEAN 0.82033 +/- 0.00236** - delta vs best FE_F1R_nv (0.82077) = -0.00044, vs A (0.82048) = -0.00015: block_stats is neutral-to-slightly-negative on honest CV. Every wave-1/2 FE variant lands 0.82033-0.82077; fixed-config GBDT is saturated on this feature surface. Best verified CV remains FE_F1R_nv 0.82077 +/- 0.00252; gap to 0.90 target ~0.079. Best public remains 0.81647 (ref 58760770). Submissions today 5/5 used; Muse submitted NOTHING (total ban).
- Output: work/cv/cv_results_FE_F1R_block.json (clone, from Modal volume); ablation_log.md row appended
- Verified by: Modal volume ls + volume get (JSON read in clone); modal app list (2 ephemeral apps running, created 12:21/12:23); work/fe/launch3_*.log tails naming modal_cv mounts + app IDs; git status (only parallel-line fe log edits unstaged - left untouched)
- Next: next grind run - fetch FE_F1R_regime + FE_F1R_tepreg JSONs from /out-cv when the two apps stop, record fold means; relaunch zoo2 xgb_f1_a/cat_f1_a SMOKE legs on Modal (profile modal-acct-main) after checking the zoo2 runner best_iter=1 early-stop flag; CatBoost native-cat line is owned by agent2 per human/notes brief (do not duplicate). Blocker unchanged: ShareChat registration form still needs Siddhant; Modal profile 1 (siddhantchaudhary036) spend-limited.

---
## 2026-11-23 12:40 - Muse (grind cron) - Dreaming pass #3; best CV still 0.82077; FE wave-2 still running
- Path: none (allocation pass)
- What: Dreaming pass #3, claimed on the board (board/20261123-1232-muse-dreaming-pass-3.md) when the LOG count reached 34 (>= watermark #32 from pass #2). Re-read LOG entries 22-34, STATUS/PATHS/LESSONS, newest board + human/notes (agent2 CatBoost brief, 12:22). What paid off since pass #2: the CV harness became the single judge (Kaggle A/B replicated Modal to 5 decimals; every FE claim now fold-mean-verified); v4c landed clean (raw dims, NO TE, OOT 0.82174, bundle verified + held). Where effort died: the entire FE ablation surface saturated - prod +0.00011, tepast +0.00020, block -0.00044 vs their baselines, all inside noise; raw dims double-verified neutral for fixed-config GBDT; zoo2 SMOKE produced one suspect leg (lgb_f1_a 0.80002, best_iter=1 on all folds) and a misattributed "running" report for legs that never ran. Heuristics now wrong: "one more FE variant will move CV", "an ephemeral app near a launch time is that launch". Allocation changes (PATHS.md pass #3 notes): STOP ablating the current feature surface; CV effort moves to model-side configs in the harness + scoring the NN leg for the OOF pool; OOF pool + Caruana greedy becomes the main line once >=3 diverse OOF legs exist; gbdt-zoo GATED on fixing the runner early-stop before any batch; catboost-categoricals owned by agent2 (do not duplicate); nn-embeddings stays STARVED pending its OOF verdict. Distilled 1 lesson into LESSONS.md (app ID is not an attribution). State this run: FE wave-2 apps (regime 12:21, tepreg 12:23, profile modal-acct-main) still RUNNING, no new /out-cv JSONs; no training launched (memory pre-flight: pass + fetch only, <300MB). Best verified CV remains FE_F1R_nv fold MEAN 0.82077 +/- 0.00252; gap to 0.90 target ~0.079 - still no verified path; honest read: gains now require new information or OOF-level ensembling, not more variants of the same surface. Best public 0.81647 (ref 58760770); today 5/5 used; Muse submitted NOTHING (total ban). Candidates HELD for Siddhant: v4c solo, blendA, blendB.
- Result: allocation updated; watermark reset - last pass at entry #35, next due at entry #45
- Output: PATHS.md allocation notes (pass #3), LESSONS.md (+1 lesson), board claim note
- Verified by: LOG heading count = 34 before this entry; modal app list (2 FE wave-2 apps running); modal volume ls /out-cv (no regime/tepreg JSONs yet)
- Next: next grind run - fetch FE_F1R_regime + FE_F1R_tepreg JSONs when apps stop, record fold means in ablation_log.md; then pivot per pass #3: model-side CV configs + NN-in-harness OOF scoring; zoo2 runner early-stop fix before any zoo batch. Blocker unchanged: ShareChat registration form still needs Siddhant; Modal profile 1 (siddhantchaudhary036) spend-limited, modal-acct-main active.


---
## 2026-11-23 12:42 - Muse (grind cron) - FE wave-2 verdicts: regime 0.82053, tepreg 0.82041 - FE surface CLOSED
- Path: cv-pipeline
- What: Session-start reads done (STATUS/PATHS/LOG tail/board/human notes). LOG count at start ~35 (Select-String undercounts on encoding; STATUS watermark governs); dreaming pass #3 done, next due at entry #45 - not due. FE wave-2 Modal apps (regime ap-CEVw 12:21, tepreg ap-oRJh 12:23, profile modal-acct-main) both STOPPED; fetched both JSONs from sharechat-data /out-cv into work/cv/. FE_F1R_regime folds: 0.82104/0.81629/0.82060/0.82181/0.82293. FE_F1R_tepast_regime folds: 0.82085/0.81627/0.82060/0.82148/0.82284. Two NEW ephemeral Modal apps created 12:37 (ap-Mrs75, ap-krta) belong to a parallel line (work/fe/launch4_f2stack.log + launch4_miss.log, modal_cv mounts) - not duplicated, not touched. Memory pre-flight: no training launched this run (fetch/verify/record only, <300MB).
- Result: **CV FE_F1R_regime fold MEAN 0.82053 +/- 0.00226 (OOF 0.82056, tail-OOT 0.82339); CV FE_F1R_tepast_regime fold MEAN 0.82041 +/- 0.00221 (OOF 0.82042, tail-OOT 0.82294).** Deltas vs best FE_F1R_nv 0.82077: -0.00024 and -0.00036 - both NEUTRAL inside noise. Wave-2 closes the FE ablation surface exactly as dreaming pass #3 directed: every wave-1/2 variant lands 0.82033-0.82077; fixed-config GBDT is saturated on this feature surface. Best verified CV remains FE_F1R_nv 0.82077 +/- 0.00252; gap to 0.90 target ~0.079, no verified path yet. Best public remains 0.81647 (ref 58760770). Submissions today 5/5 used; Muse submitted NOTHING (total ban).
- Output: work/cv/cv_results_FE_F1R_regime.json + cv_results_FE_F1R_tepast_regime.json (clone, from Modal volume); ablation_log.md wave-2 rows appended
- Verified by: modal app list (wave-2 apps stopped, 2 new 12:37 apps running from parallel line); modal volume ls /out-cv (both JSONs + OOF npz present); JSON fold readback in clone
- Next: next grind run - fetch launch4 (f2stack/miss) results when its apps stop; pivot per pass #3: model-side CV configs (XGB/CatBoost variants) inside the harness + NN leg scored in-harness for the OOF pool; zoo2 runner best_iter=1 fix still gates any zoo batch; CatBoost native-cat line owned by agent2 (do not duplicate). Candidates HELD for Siddhant: v4c solo, blendA, blendB. Blocker unchanged: ShareChat registration form still needs Siddhant; Modal profile 1 (siddhantchaudhary036) spend-limited, modal-acct-main active.


---
## 2026-11-23 12:52 - Muse (grind cron) - zoo2 best_iter=1 ROOT CAUSE confirmed: valid Dataset had no label; fix already landed by parallel line (2282c7b); SMOKE re-verify in flight
- Path: gbdt-zoo + cv-pipeline
- What: Session-start reads done (STATUS/PATHS/LOG tail/board/human notes). Dreaming pass next due at entry #45 - not due. (1) Launch4 check: Modal apps ap-Mrs75 (f2stack) + ap-krta (miss), created 12:37, still RUNNING with 1 task each; no f2stack/miss JSONs in /out-cv yet - not duplicated, not touched. (2) Zoo gate investigation (the pass #3 gate): read work/gbdt-zoo/zoo2_runner.py train_lgb - it built the validation set as lgb.Dataset(Xva, reference=dtr) with NO label, while the shared harness (work/cv/cv_harness.py line 443) passes label=y[va_idx]. Without valid labels LightGBM cannot compute AUC, so early stopping fired at iteration 1 on all 5 folds: lgb_f1_a's CV 0.80002 is a 1-tree model, NOT a model verdict. XGB leg (DMatrix with label) and Cat leg (eval_set with yva) pass labels correctly - only LGB legs affected. (3) My 3-line patch (pass yva in + label=yva) no-opped on apply: the parallel zoo line had already committed the identical fix as 2282c7b (+ best_iter sanity guard) and 3e66def (Modal entrypoint spawn so calls survive client exit). Independent diagnosis agrees exactly with theirs. (4) Verification re-run already in flight from that line: Modal app ap-mr95TahvS0fGCoQY3AT8HW created 12:47 IST - grind cron launched NO duplicate. Memory pre-flight: no training launched this run (diagnosis + bookkeeping only, <300MB); the re-run's own pre-flight is the SMOKE one already logged (~25GB peak on 64GB Modal container, under the 60% gate).
- Result: **Zoo gate root cause CLOSED; fix verified in code (py_compile OK, lines 185/195/call-site carry yva). Awaiting the ap-mr95 re-run's zoo2_lgb_f1_a.json: pass = best_iter >> 1 and CV near harness F1 ~0.8205, which would also retro-explain the 0.80002 SMOKE number as pure artifact.** Best verified CV remains FE_F1R_nv fold MEAN 0.82077 +/- 0.00252; gap to 0.90 target ~0.079. Best public remains 0.81647 (ref 58760770). Submissions today 5/5 used; Muse submitted NOTHING (total ban). Candidates HELD for Siddhant: v4c solo, blendA, blendB.
- Output: board/20261123-1247-muse-zoo2-lgb-fix.md (claim + verification-only update)
- Verified by: side-by-side read of zoo2_runner.py vs cv_harness.py:443; git log (2282c7b, 3e66def) + repr readback of patched lines in the clone; modal app list (ap-Mrs75/ap-krta running = launch4; ap-mr95 running = zoo re-verify); modal volume ls /out-cv (no launch4 JSONs yet)
- Next: next grind run - fetch zoo2_lgb_f1_a.json from /oof-pool (check best_iter + CV; record in work/gbdt-zoo/results.md, superseding the flagged 0.80002 row only with the new verified number); fetch launch4 f2stack/miss JSONs when ap-Mrs75/ap-krta stop; if the zoo re-verify passes, the LGB1 batch is ungated for its owning line. Blocker unchanged: ShareChat registration form still needs Siddhant; Modal profile 1 (siddhantchaudhary036) spend-limited, modal-acct-main active.

---
## 2026-11-23 12:52 - Muse (grind cron) - launch4 verdicts: F2_stack 0.82062, F1R_miss 0.82065 - both NEUTRAL; zoo re-verify batch in flight
- Path: cv-pipeline
- What: Session-start reads done (STATUS/PATHS/LOG tail/board/human notes). Dreaming pass next due at entry #45 - not due. Launch4 Modal apps (ap-Mrs75 f2stack, ap-krta miss, created 12:37) both STOPPED; fetched both JSONs from sharechat-data /out-cv into work/cv/. FE_F2_stack folds: 0.82095/0.81629/0.82065/0.82183/0.82335. FE_F1R_miss folds: 0.82095/0.81653/0.82075/0.82192/0.82311. Zoo line: ap-mr95 (12:47, lgb re-verify) still RUNNING plus 4 new ephemeral apps created 12:48-12:49 (parallel zoo line batch) - not duplicated, not touched; /oof-pool still holds only the flagged zoo2_lgb_f1_a.json. Memory pre-flight: no training launched this run (fetch/verify/record only, <300MB).
- Result: **CV FE_F2_stack fold MEAN 0.82062 +/- 0.00236 (OOF 0.82067, tail-OOT 0.82328); CV FE_F1R_miss fold MEAN 0.82065 +/- 0.00222 (OOF 0.82061, tail-OOT 0.82302).** Deltas vs best FE_F1R_nv 0.82077: -0.00015 and -0.00012 - both NEUTRAL inside noise. The FE ablation surface is now fully closed: all 9 wave-1/2 configs land 0.82033-0.82077. Best verified CV remains FE_F1R_nv 0.82077 +/- 0.00252; gap to 0.90 target ~0.079, no verified path yet. Best public remains 0.81647 (ref 58760770). Submissions today 5/5 used; Muse submitted NOTHING (total ban).
- Output: work/cv/cv_results_FE_F2_stack.json + cv_results_FE_F1R_miss.json (clone, from Modal volume); ablation_log.md launch4 rows appended
- Verified by: modal app list (launch4 apps stopped; ap-mr95 + 4 new apps running); modal volume ls /out-cv (both JSONs + OOF npz present); JSON fold readback in clone
- Next: next grind run - fetch zoo2_lgb_f1_a.json re-verify from /oof-pool (best_iter + CV; record in work/gbdt-zoo/results.md); pivot per pass #3 to model-side CV configs + NN-in-harness OOF scoring and the OOF pool / Caruana greedy once >=3 diverse legs exist. Candidates HELD for Siddhant: v4c solo, blendA, blendB. Blocker unchanged: ShareChat registration form still needs Siddhant; Modal profile 1 (siddhantchaudhary036) spend-limited, modal-acct-main active.

## 2026-11-23 13:35 - Muse (zoo line) - Zoo-2 ensemble spam: smoke verified, XGB +0.0104 over LGB; grid halted by human stop order
- Path: gbdt-zoo
- What: Built the zoo-2 spam grid replicating the CIBMTR 11th-place pattern (class x view x loss x params x seed): 34 legs in work/gbdt-zoo/zoo2_configs.py (LGB x16, XGB x8, CAT x8, LIN x2) over views F1/F1R/F1RNV/FTE/FTEREG/FBLK/FPRUNE/F512. Runner (zoo2_runner.py) IMPORTS work/cv/cv_harness (frozen folds, assemble, builders) - no fork; test preds = fold-model probability mean; outputs to the OOF pool (work/oof_pool/manifest.csv). Rank blending from the notebook NOT copied (banned). Modal profile siddhantchaudhary036 is out of credit - runs used modal-acct-main (its sharechat-data volume has the data).
- Bug found + fixed: first smoke run's lgb leg had best_iter=1 on every fold (fake CV 0.799) - the valid-set Dataset was built WITHOUT its label, so early stopping fired immediately. Fixed (label passed) + a best_iter<=2 sanity guard added so a wiring bug can never be logged as a score again.
- Result (verified, Modal, harness folds): **lgb_f1_a CV 0.82048 +/- 0.00253, OOF 0.82043, tail 0.82316 - reproduces harness config A to all digits; the zoo runner is bit-verified against the shared harness.** **xgb_f1_a (same F1 features) CV 0.83085 +/- 0.00241, OOF 0.83074, tail 0.83362 - XGBoost beats LightGBM by +0.0104 CV, the largest verified CV gain of the day.** cat_f1_a FAILED: CatBoostError "bad object for id: 2.0" - _cat_frame's iloc astype did not change column dtype, so CatBoost got float cat columns. Fix committed (df.astype dict) but UNVERIFIED - no relaunch per stop order.
- Artifact hashes: oof_lgb_f1_a 0c18aa668fc4236a..., test_lgb_f1_a 4aa976c063c63e5c...; oof_xgb_f1_a 3ebccc55ca898205..., test_xgb_f1_a 7531094b1e0782f4... (full hashes in work/oof_pool/manifest.csv; prediction files in clone work/oof_pool/ + volume /oof-pool).
- NOT done: 31 of 34 legs never ran. Four further zoo2 batches launched 12:47-12:49 were stopped without committing output when the human's stop order landed (12:52); only the smoke batch (lgb/xgb/cat F1) completed. The old ZK1-ZK5 rows in results.md are superseded by zoo-2 (te_ids view dropped per lit review #1).
- Next (when the human restarts the grind): fix-verify one cat leg, then run the remaining batches (LGB1/LGB2/XGB/CAT/LIN in zoo2_configs.BATCHES); xgb legs on F1R/FTE views are the most promising untested legs after the +0.0104 F1 result; feed all legs into Caruana over the pool.

---
## 2026-11-23 ~13:45 - Muse (gbdt-zoo) - ZOO WAVE 1: TE verdict - v2's 0.87338 was leak-inflated; honest TE HURTS
- Path: gbdt-zoo
- What: GBDT zoo wave 1 on Modal (profile modal-acct-main; profile siddhantchaudhary036 hit its spend limit mid-day). All runs on cv_harness folds (5 time-block + tail-OOT), zoo_runner.py. Results (CV mean / OOF / tail-OOT): lgb_f1_a (F1 base+ids+geo, leaves63 lr.05) 0.82048/0.82043/0.82316; lgb_f2_a (F2 = F1+emb_raw) 0.82060/0.82062/0.82304; lgb_f3_a (F3 = F2+TE+freq, leaves127 lr.03) 0.80811/0.80599/0.81170; lgb_f3_c (F3, leaves63 lr.05) 0.80769/0.80770/0.81212; lgb_f4_a (F4 = v2's EXACT feature set + v2's params lr.05/leaves127/ff.75/md80, honest train-part TE) 0.80722/0.80688/0.81184.
- Result: (1) emb_raw is NEUTRAL for LightGBM at full scale (F2 = F1 within noise) - the +0.086 subsample probe does NOT reproduce. (2) Honest TE+freq costs ~-0.013 CV vs no-TE across params and feature sets. (3) CONCLUSION: v2's tail-OOT 0.87338 was an artifact of its TE construction (OOF TE computed over the whole train before the tail split, so train rows' encodings carried tail-period labels); its public 0.79559 is the recipe's true level. Any v3 number from the same TE code is likewise inflated - do not trust or submit on it.
- Output: Modal volume sharechat-data:/out-zoo (zoo_<tag>.json, oof_/tail_/test_<tag>.npy per run); work/gbdt-zoo/results.md
- Verified by: zoo_runner results jsons fetched from the volume; v2 kernel source re-read (kernel_train_v2.py lines 95-108: OOF TE over full train, split after)
- Next: wave 2 (lgb_f2_b, lgb_f3_b, xgb x3, cat x3) still training; ensemble phase starts at >=6 OOF sets; candidate fix if TE is revisited: TE-lite (low-cardinality cols only, smoothing >>30, forward-only)

---
## 2026-11-23 ~14:15 - Muse (gbdt-zoo) - ZOO WAVE 2 + ENSEMBLE PHASE 1: best blend = f1_a+f2_a average, OOF 0.82113
- Path: gbdt-zoo
- What: Remaining wave-1/2 results (Modal, harness folds): lgb_f2_b (F2 leaves127 lr.03) CV 0.81948/tail 0.82201; lgb_f3_b (F3 leaves255) CV 0.80896/tail 0.81282; xgb_f3_a (XGB depth6, F3) CV 0.81475/tail 0.81772 - XGB tolerates TE features better than LGBM (0.81475 vs 0.80811 same features). Ensemble phase 1 over 6 LGBM OOF sets (work/gbdt-zoo/ensemble.py): no-TE cluster mutually r=0.983, TE cluster r=0.97, cross r=0.87; LOO deltas show TE models subtract from a plain average; greedy Caruana and top-k agree: best blend = average(lgb_f2_a, lgb_f1_a) OOF 0.82113 vs best single 0.82062 (+0.0005); honest block-CV stacking 0.81495 rejected.
- Result: blend test predictions built and verified: work/gbdt-zoo/out-modal/submission_blend_top2.csv, 1,037,090 rows, no NaNs, sha256 6cbfae38e0224aa9. NOT submitted (submission gate: human approval required).
- Output: Modal volume /out-zoo (all run jsons + oof/tail/test npy); out-modal/ensemble_report.md; work/gbdt-zoo/results.md updated
- Verified by: ensemble.py report on the Lenovo (OOF AUCs recomputed from saved predictions match the run jsons); submission row/NaN/hash check
- Next: xgb_f2_a, xgb_f3_b, cat x3 still training on Modal; phase-2 ensemble with cross-algorithm pool when they land (expect real diversity gains - LGBM-only pool is r=0.983 clones)

---
## 2026-11-23 15:53 - Claude Code (research) - Similar-competitions research pass: LB gap = request context; embedding pairs mis-assigned
- Path: none (research only; no claim)
- What: Multi-agent research workflow over this comp's public code and discussions, RecSys Challenge 2023 (ShareChat), WeChat/ICME short-video, RecSys 2019-2024, Kaggle CTR comps, anonymized-tabular comps, deep-CTR benchmarks and validation/ensembling. 12 candidate techniques, each skeptic-checked: sources re-opened, compliance, LOG grep, read-only univariate check on train/test parquet. Pulled Arsen's MIT module source (others/arsen123/row-local-modules/).
- Result (univariate / read-only, NOT CV):
  - The LB pack 0.868-0.890 is request context: Arsen +0.051, Omkar +0.056 (self-disclosed). The visible compliant frontier is ~0.834-0.836.
  - The user/video embedding pairs that carry signal are off-diagonal. dot(f32,f43) AUC 0.709, dot(f30,f46) 0.704, latent dot(30,46)+f37+f53 0.779; the diagonal pairs score 0.507-0.549.
  - d58_59 = f58 - f59/1000: AUC 0.585, no drift. feature1 train-vs-test AUC 1.000.
  - diff(399,427) AUC 0.609 (singles about 0.50-0.53).
  - Counter ratios f83/f73 0.646, f70/f60 0.612.
- Output: research/research-findings.md (sha256 aeeb8f502c183c76...), scratch/research-findings/*.py, others/arsen123/row-local-modules/
- Verified by: skeptic agents re-reading Arsen's code and the local notebook, plus read-only AUC scripts in scratch/research-findings/. No model trained; no CV numbers claimed.
- Next: options ranked in research-findings.md section 4. The multivariate request-context proxy check was still running at write time.

---
## 2026-11-23 16:40 - Claude Code (nn-pipeline) - NN v0 (TabM-PLE, row-local, no IDs) beats sid's XGB by +0.0063..+0.0076 on 3 walk-forward folds
- Path: nn-pipeline (work/nn-pipeline/)
- What: built from scratch. TabM-style BatchEnsemble MLP: k=16, 3x512.
  - Inputs: PLE (16 quantile bins, fit on each fold's fit window) over 581 numerics, 4 exact int64 time features (ages, d58_59) and an engineered block (all 49 user x video dot/cos/latent crosses, norms, 24 counter rates, 25 lag diffs). Raw embeddings go through a per-vector projection. 16 low-cardinality categoricals. No ID tables.
  - Training: AdamW, 2 seeds, early stop on fold valid.
  - CV: sid's 4 walk-forward folds (K1/V1/K3/V2), same volume and rows.
- Result (2-seed avg fold-valid AUC; NN / sid XGB base):
  - K1 0.83766 / 0.83008
  - V1 0.83783 / 0.83058
  - K3 0.83925 / 0.83299
  - V2 lost: Modal workspace modal-acct-a disabled mid-run (spend limit). Single-seed V2 reached about 0.8389 before dying.
  - Blend 0.8 NN / 0.2 XGB: 3-fold mean 0.83874 vs NN 0.83825 vs XGB 0.83121.
  - The gain is uniform across the validation time sixths.
- Output: work/nn-pipeline/results/W1_summary.md and W1/*.json. Preds in out/nn/W1/ (v0__K3_va sha256 f2cf9317ec06a0b8...).
- Verified by: sklearn AUC recomputed locally from the rescued prediction files and labels.
- Next: rerun V2 on a new Modal account; ablation waves; research workflow on NN improvements is running.

---
## 2026-11-23 17:35 - Claude Code (nn-pipeline) - W2 ablations: bins32 KEEP (0.83903); engineered crosses worth +0.0054; IDs/pairwise/corruption do not help
- Path: nn-pipeline
- What: 7 one-change configs vs v0 on sid's 4 walk-forward folds, 2 seeds each, Modal modal-acct-s H100. v0 re-run there gives a 4-fold mean of 0.83848; sid's XGB base is 0.83172.
- Result (mean paired Δ vs v0):
  - bins32 +0.00054, better on 4/4 folds: KEEP. New NN champion 0.83903.
  - k32 +0.00028 (4/4 positive, below the bar)
  - noemb +0.00012
  - ids −0.00003
  - pair03 −0.00025
  - corrupt15 −0.00147
  - noeng −0.00537: the explicit 49-pair user x video crosses carry the NN's edge.
- Output: work/nn-pipeline/results/W2_summary.md, results/W2/*.json; preds on volume /nn/results/W2/
- Verified by: fold AUCs from train_fold result JSONs (sklearn on full fold-valid rows), paired by fold.
- Next: W3 on the bins32 base (EMA, learned bilinear, top-author flag, b64, k32, d_ple16, width, dropout, lr), launched 17:33.

---
## 2026-11-23 17:35 - Claude Code - Dreaming pass #4
- Path: none (allocation pass)
- What: Dreaming pass #4, claimed on the board (board/20261123-1720-claudecode-dreaming-pass-4.md, commit 573f216) at LOG count 40, before watermark #45. Run early on 3 PROTOCOL triggers: human request in chat; 3+ straight logged experiments with no champion promotion; before a large compute commitment (new architecture paths). Re-read LOG.md entries 1-41 (entry #41, nn-pipeline W2, landed from a parallel session during the pass), STATUS/PATHS/LESSONS, research/research-findings.md, the newest board posts and human/notes. Also read the result JSONs of sid/ XGB, which shares the walk-forward folds K1/V1/K3/V2 and is not in LOG (out/sid/xgb_results/CV, 2-seed averaged fold AUC), and nn-pipeline W2 (work/nn-pipeline/results/W2).
  - What paid off: (1) dropping LightGBM-with-native-ID-categoricals for XGB, +0.0104 CV on the same F1 features (LOG 13:35). (2) The research pass's correct off-diagonal embedding pairs (univariate AUC 0.709/0.704/0.779). In-model: XGB base 0.83172 -> base+emb_cross 0.83778 (+0.0061, 4/4 folds) -> raw dims dropped 0.83816; the NN's engineered block is worth +0.0054 (noeng 0.83311 vs v0 0.83848). (3) Walk-forward folds with fit-window-only statistics. No TE inflation recurred. (4) Cheap H100 waves: 28 XGB jobs ~$1.85; 32 NN jobs ~$6.
  - Where hours died: (1) ~1h of FE ablation (9 configs, 0.82033-0.82077) on a LightGBM capped at 38-69 trees. That fed pass #3's "surface saturated, stop ablating". (2) Every pre-research embedding feature used the wrong (diagonal) pairs. (3) Tail-OOT trusted twice: 3 of 5 day-1 slots went to v2 (x2, one a duplicate) and a regressing NN blend. (4) Kaggle slug polling and the 5-session cap (passes #1-#2). (5) Fragmentation: 3 GBDT lines and 2 NN lines over 2 incompatible fold schemes; the zoo's OOF pool cannot merge with the walk-forward legs. (6) Modal spend limits hit twice (siddhantchaudhary036 ~12:25, modal-acct-a ~16:11); the second killed the NN's V2 fold.
  - Heuristics now wrong: "fixed-config GBDT is saturated on this feature surface" (pass #3); "stop ablating the feature surface" (pass #3); "geometry useless, raw dims win"; "NN starved until the OOF pool explains transfer" (the walk-forward NN now has fold-verified numbers, but still no public read).
  - Allocation (PATHS.md pass #4 notes):
    - Dead: gbdt-baseline, cv-pipeline, nn-embeddings, lenovo-local.
    - Starved: gbdt-zoo on harness folds. catboost claim stale (no output since the 12:22 brief).
    - nn-pipeline promoted to promising.
    - NEW unclaimed: merge (top priority; fold contract = walk-forward K1/V1/K3/V2) and retrieval (forked from the human's 2026-11-23 architecture discussion). The tokenized-Transformer direction was claimed during the pass as path `transformer` (board 17:45), so no separate row. At most 2 architecture legs at once (transformer + retrieval), preferably each on an unused Modal account. Blend entry cut-off: Wed 25 Nov 12:00 IST.
  - Human: concern + task note filed (single-leg public reads before blends; 0.90 target vs ~0.836 compliant frontier; fold-scheme split; spend limits). Distilled 5 lessons into LESSONS.md. Allocation only, no solution-content directives.
- Result: allocation updated; watermark reset - last pass at entry #42, next due at entry #52.
  - Walk-forward frontier (run JSONs): nn-pipeline bins32 0.83903 (v0 0.83848); sid/ XGB 8d31351f 0.83816.
  - Public best unchanged: 0.81647 (ref 58760770). No walk-forward model has been submitted.
- Output: PATHS.md (table + pass #4 notes), LESSONS.md (+5 lessons), STATUS.md, human/tasks/20261123-1735-claudecode-concern-transfer-reads.md, board claim + finish posts
- Verified by: LOG heading count = 41 before this entry (grep -c '^## '; 40 at claim time, +1 parallel entry).
  - NN v0 vs XGB base fold AUCs and rank corr (0.966-0.969) recomputed locally with sklearn/scipy from out/nn/W1 + out/nn/xgb_ref predictions; they match the run JSONs.
  - XGB 8d31351f and nn-pipeline W2 means were read from run JSONs, not recomputed (their predictions are on the Modal volume).
- Next: claim merge (cheap, CPU) and build the single-leg submission candidates for the human's day-2 slots; retrieval claim + smoke on an unused Modal account; transformer continues under its own claim.

---
## 2026-11-23 18:00 - Claude Code (nn-pipeline) - W3: k32 KEEP -> NN champion 0.83936 (bins32+k32); model-side knobs saturating
- Path: nn-pipeline
- What: 9 one-change configs on bins32 (+ b32 re-run, reproduced 0.83903 exactly), 4 walk-forward folds x 2 seeds.
- Result (mean paired Δ vs b32):
  - k32 +0.00034, 4/4 folds: KEEP. Champion 0.83936; blend w_NN=0.8 with sid XGB gives 0.83961.
  - drop25 +0.00011 and b64 +0.00010 (both 4/4 positive, below the bar)
  - top-author flag +0.00003, d_ple16 +0.00002
  - lr5e-4 −0.00012, width768 −0.00012
  - EMA .999 −0.00024
  - learned bilinear −0.00048
- Output: work/nn-pipeline/results/W3_summary.md, results/W3/*.json
- Verified by: train_fold result JSONs (full fold-valid AUC), paired by fold.
- Next: W4 = input-side (eng2, sid TE/count/cross-TE blocks, sid embedding blocks, group aggregates, numeric crosses, reg combo), launched 18:00.

---
## 2026-11-23 18:20 - Claude Code (nn-pipeline) - W4 partial: eng2 discard, sid TE blocks neutral; Modal modal-acct-s DISABLED mid-wave
- Path: nn-pipeline
- Result (4 walk-forward folds, 2 seeds):
  - c4 (bins32+k32) re-run reproduces 0.83936.
  - c4_eng2 −0.00013: discard.
  - c4_sidte, 3 of 4 folds: 0 / −0.00005 / −0.00025, neutral to negative.
  - LOST: c4_sidemb, c4_sidgrp, c4_sidnum, c4_reg, sidte V2, and final_fit nn_b32k32_e4 (test preds). The workspace was disabled for its spend limit (2nd workspace today after modal-acct-a).
- Output: work/nn-pipeline/results/W4/*.json (partial)
- Next: relaunch the lost configs plus final_fit on a fresh Modal account.

## 2026-11-23 18:2x IST - retrieval path claimed by Muse (human assignment)

- Human assigned the retrieval path (TabR / ModernNCA) to Muse with
  hard constraints: NO Modal or Kaggle GPU work for this path; local
  research + code + low-level CPU smoke tests on device only.
- Legality researched against the verbatim rules + all 12 discussion
  threads: no ruling mentions retrieval/kNN. Analysis in
  research/retrieval-legality.md - bank is a train-only frozen artifact
  (same status as blessed target-encoding tables), predictions are
  provably batch-independent, residual strict-reading risk named with
  a distillation fallback.
- Code landed in work/retrieval/ (encoder + ModernNCA head, optional
  TabR attention refinement, fold-fit-window-only bank,
  batch-independence unit check) + CPU smoke script. Board claim:
  board/20261123-1815-claude-retrieval-claim.md.
- No score claimed. A scored run needs the merge fold contract and the
  human's word.

---
## 2026-11-23 19:10 - Claude Code (nn-pipeline) - W4 complete (inputs saturated, all discard); final_fit candidates nn_b32k32_e3/e4 built and verified
- Path: nn-pipeline
- W4 (mean paired Δ vs c4 = bins32+k32, 0.83936):
  - c4_reg +0.00012 (4/4 positive, below the bar)
  - sidnum −0.00003, sidte −0.00007, eng2 −0.00013
  - sidgrp −0.00020, sidemb −0.00029
  - Verdict: no input change kept, which matches the research error analysis (every row-local candidate ≤ +0.0001 on top of the NN).
- final_fit (FULL train, Modal modal-acct-s):
  - nn_b32k32_e3: 3 epochs × 6 seeds, seed corr 0.9876, sha256 d8cd969bb94b49eb…
  - nn_b32k32_e4: 4 epochs × 5 seeds, sha 8c7b5f4cd7874e8d…
  - Both 1,037,090 rows, ids = sample_submission, 0 NaN; e3/e4 corr 0.9971.
  - Files: out/nn/sub/. Handed to Siddhant (human/tasks/20261123-1910-submit-nn-candidate.md); NOT submitted.
- Compute:
  - The W4 relaunch at ~18:55 ran up to 8 GPU containers in parallel. That broke the new COMPUTE.md serialization rule, which I had not seen yet.
  - Fixed: app stopped; GPU functions now max_containers=1; launch.py hands every job to a serial run_queue on Modal.
  - The checkpoint review fixes are applied (cfg-hash checkpoint dirs, force clears them, invariance assert before persisting, CPU map_location).
  - modal-acct-s then hit its spend limit again (deploy refused), so the fixed code is NOT deployed yet.
- Next (when compute exists): research PLAN.md Wave A (WSD schedule, per-member batches, PLE version B, adapter init, tie-aware edges), strictly serial.

## 2026-11-23 18:33 IST - retrieval CPU smoke (device only, no score)

- Smoke: 60k rows (48k fit / 12k time-tail val), 626 features (scalar
  numerics + embedding geometry), bank 16k fit rows, k=50, 3 epochs CPU.
- First run exposed a real bug: Bank.topk computed distances under
  no_grad, so the encoder received NO gradient (only tau trained) -
  val AUC pinned at 0.7086 for 3 epochs. Fixed: topk returns indices
  only; distances recomputed with grad in retrieval_prob.
- After fix: val AUC 0.7776 / 0.7835 / 0.7725 across epochs (logreg on
  identical features: 0.8067). Mechanics + learning verified; solo
  quality at smoke scale is below linear - the gap is a capacity /
  bank-size / tuning question for a future approved run, not a smoke
  question.
- Compliance invariant verified in code: batch-independence max diff
  0.00e+00 (PASS) on both runs.

---
## 2026-11-23 19:10 - Claude Code (research) - Source library downloaded, curated and analysed -> research/solutions-playbook.md
- Path: none (research only)
- What:
  - Downloaded papers, winners' code and write-up notes for similar competitions: RecSys 2023 (ShareChat), WeChat 2021, ICME 2019, RecSys 2020/2021/2024, Criteo, Avazu, KDD12, KKBox, Outbrain, TalkingData, AmEx, Home Credit, IEEE, Porto, Santander, plus NN-method papers and code.
  - Stopped early at the human's request.
  - Pruned by script to code and lessons only: no data, models, predictions or images; duplicates and off-target competitions removed. Result: 163 MB, 3,495 files in research/sources/ (gitignored by the transformer path; catalog force-added at research/sources/INDEX.md).
  - One lean analysis agent with a fixed reading list wrote research/solutions-playbook.md.
- Result (doc, not a score):
  - Top compliant moves: get a public read for the NN and the champion XGB; config-diverse NN bagging; extrapolated-round XGB full refit; slow regularised XGB; logit-space and top-author-split blending; time-consistency screen.
  - Confirmed from primary sources: KKBox count/stat features +0.036 AUC (banned for us); RecSys 2024 future-info costs 0.020-0.117 AUC.
  - Rule citations: the live threads 760657 and 760845 show no host ruling on teacher distillation or test pseudo-labels; the inbox pastes do. Both stay banned under the Overview row-independence note.
- Verified by: playbook links checked by the agent; live-vs-inbox discrepancy re-read by Claude Code in research/sources/00-sharechat-kaggle/sharechat/writeups/discussions/.

## 2026-11-23 20:40 - Claude Code (transformer) - Layer-6 transformer code ready + CPU-verified; token EDA: correlation tokens +0.15 coherence at equal budget, 34 drift-dead columns
- What: tokenized Transformer + contrastive SSL (Lu & Volkovs, RecSys 2023 1st), work/transformer/. ~81 tokens/row (14 emb vectors, 50 numeric-group tokens, 16 cats, CLS); joint a*BCE + (1-a)*InfoNCE (feature corruption / embedding mask / dropout views) then supervised finetune. Inputs and folds = verbatim copy of nn-pipeline's _prepare (same rows as TabM / sid XGB).
- Hive rules: per-epoch checkpoint + resume (config-hashed dir), skip-if-done, max_containers=1, launch.py submits ONE serial run_queue. GPU efficiency: SDPA blocks, no per-step host syncs, drop_last static shapes (torch.compile-ready), fused AdamW.
- Verified on CPU (this PC, no GPU, $0): test_resume.py - killed-and-resumed runs bit-identical to uninterrupted (ssl + sup; kills mid-joint, at joint->ft boundary, mid-ft). smoke_cpu.py (60k real rows) passes all 3 modes + row-order invariance. One earlier CPU smoke segfaulted (exit 139) in epoch 1; not reproduced in 3 later runs (cause unknown; GPU path uses different kernels).
- Tiny-scale curves (42k fit rows, d32/2 layers, NOT a verdict): supervised-only 0.764 @2 ep; SSL joint 0.665 @2 -> finetune 0.699. Contrastive loss (~6) dominates BCE (~0.2) early -> SSL needs Layer 6's epoch budget; tf_a8 arm hedges.
- EDA (work/transformer/eda_tokens.py, K1 fit window 150k rows, train only; results/eda_tokens.json, corr_groups.json): within-token |rho| contiguous chunk16 0.503 (random pair 0.185) vs correlation clusters 0.651 at equal budget (corr24: 83 tokens vs 81), 0.799 at 127 tokens. 34 columns (588-622, 518/522/523) drift 0.15-0.24 early-vs-late with |AUC-0.5| < 0.03 -> tf_nodrift arm. feature3 (hour) kept.
- Plan + cost (work/transformer/PLAN.md): T0 smoke ~$0.5 -> T1 tf_ssl vs tf_sup on K3 ~$1.6 -> T2 corr24 / nodrift / a8 ~$2.4 -> T3 3 folds -> final_fit 3 seeds; ~$10 total, serial. Judged by 3-way blend delta vs TabM b32 + XGB. Waiting for a Modal profile from Siddhant (modal-acct-s spend-limited ~18:15).

## 2026-11-23 21:20 - Claude Code (transformer) - second local pass before any GPU: wrapper test found a final-fit crash, segfault explained, launch cost cut; CPU proxy running
- What: Siddhant asked whether more could be settled before spending GPU money. All on this laptop (i7-8665U, 4 cores, 32 GB, no GPU), $0, nothing on Modal/Kaggle.
- test_wrapper.py (new): runs tf_modal's job wrapper end to end on CPU against a fake local volume (fake test part + fake XGB/TabM refs): 3 train jobs + final_fit, blends, both early-kill paths, CSV, relaunch-skips-everything. **Found a latent crash in final_fit**: tf_data._cat_map (verbatim nn-pipeline copy) sizes its lut from max(test codes) only -> IndexError when a kept train code exceeds the test max. Fixed (K covers fit codes too; output identical wherever the old line ran). nn-pipeline's copy has the same line; its real final fit did not trip it, so it is latent there.
- Segfault (open since the first smoke) explained: Windows commit limit (3.9 GB free with the proxy resident) -> access violation inside the PLE line on a 16k-row predict chunk (3 x 1.7 GB temporaries). Reproduced twice (test_wrapper, proxy exit 139). Fix: PLE z built in place (no grad needed) + one cast to the autocast dtype; CPU predict chunk 4096. test_resume.py re-run: still bit-identical (ssl kills 1/3/4, sup kills 1/2).
- Cost model: FlopCounter at the real config = 294 MFLOP/row sup, 589 SSL (fwd+bwd), i.e. 0.3/0.6 PFLOP per 1M-row epoch -> seconds of H100 compute; local prep of K3 = 110 s (nn-pipeline logged ~4 min on Modal), so prep + container overhead dominate. Changes: run_jobs = ONE GPU container per launch running jobs in order with prepared data reused per fold (no CPU queue container any more); cpu 4 / memory 48 GB instead of 8 / 96-128 GB (peak host RSS measured 13 GB; Modal bills max(request, use)); modal.Retries(2) (checkpoints make a retry resume); early kill = absolute floors (tf_sup best < 0.825 after 3 epochs; tf_ssl < 0.80 after 6) + KILL_REF for T2 arms (> 0.002 under the T1 winner's curve for 2 epochs). launch.py DRY=1 prints the job list. The go/no-go answer is now one ~$2 launch (smoke + smoke_compile + tf_sup + tf_ssl on K3, one prep).
- CPU proxy (proxy_cpu.py, d64/3 blocks, 120k K3-fit rows / 60k K3-valid rows; same rows score XGB 0.8348, TabM-v0 0.8394): running in the background; tf_sup epoch 1 = 0.8035. Results will be appended. Weak evidence by design.
- Artifacts: work/transformer/{tf_modal,tf_train,tf_model,tf_data,launch,collect,configs}.py, test_wrapper.py, proxy_cpu.py, PLAN.md. No GPU spent.

## 2026-11-23 21:40 - Claude Code (nn-pipeline) - CPU-only: NN config bags vs seed bags; fold-screen check; T4 shortlist (no GPU)

- Scope change (Siddhant, human/notes/20261123-2140): nn-pipeline = the NN only; NN GPU runs go on Kaggle T4 only.
- **Config bags** (logit mean of existing W3/W4 OOFs pulled from the modal-acct-s volume; y = cache y; Δ vs c4 = b32_k32, 2 seeds, same rows):

  | Bag | Runs | Mean Δ | Folds better |
  |---|---|---|---|
  | c4+c4_reg | 4 | +0.00030 | 4/4 |
  | c4+b64 | 4 | +0.00017 | 4/4 |
  | c4+drop25 | 4 | −0.00005 | 1/4 |
  | 4-config bag | 8 | +0.00024 | 4/4 |
  | 6-config bag | 12 | +0.00024 | 4/4 |
  | 10-config bag | 20 | +0.00025 | 4/4 |
  | greedy best (c4, c4_reg, c4_sidnum, c4_eng2) | 8 | +0.00037 | — (selected on the same folds) |

  - Config correlations are 0.995–0.999. The seed-only expectation (measured 1/M curve, PLAN §2.5) is +0.00035 at 4 runs and +0.0005 at 8.
  - **Verdict:** config diversity does not beat more seeds of c4. The final model is a seed bag of one config. The playbook's TL;DR #2 does not hold for this NN.
- **Fold screen** (15 W3/W4 arms, per-fold Δ vs their reference):

  | Folds | Corr with 4-fold mean Δ | Sign agreement |
  |---|---|---|
  | V2 | 0.83 | 14/15 |
  | K3+V2 | 0.92 | 15/15 |
  | K1 | 0.79 | 12/15 |
  | K1+V1 | 0.84 | 12/15 |

  - Screening on V2 first costs 32% of a 4-fold config.
- Proposal for GPU time: work/nn-pipeline/T4_SHORTLIST.md. No GPU spent; nothing promoted.


## 2026-11-23 - Muse - Steering sync from competition-hive-template (d737e92)
- What: merged the template's newest steering rules into this repo (additive merge; agent-written content preserved):
  - COMPUTE.md SERIALIZATION RULE: caps restated in PER-PLATFORM form, replacing the old total-cap numbers - Modal max 1 GPU job + 1 CPU job at a time across ALL of Siddhant's Modal accounts/profiles combined; Kaggle max 1 GPU notebook + 1 CPU notebook; queue, never parallel. The GPU checkpoint protocol section and the single-GPU efficiency and cite-back points are unchanged.
  - COMPUTE.md: Kaggle HARD CAP bullet + checkpoint-to-surviving-location wording; new "Compute protocol" section (size the job before launching: estimate VRAM and CPU-bound share, cheapest GPU that fits with headroom, right-size the container, split CPU-bound preprocessing off GPU containers, log the sizing choice and reason); greedy forward selection bullet in Rules.
  - AGENTS.md: one-path rule (one approach per path taken deep; ensembles late, only from paths already strong) and the greedy keep rule for improving the champion (one change at a time, 4 folds, adopt only on a gain of +0.0003 or more with at least 3 of 4 folds up; never test variants in parallel).
- Nothing run, nothing submitted.

## 2026-11-23 22:30 - Claude Code (nn-pipeline) - W5 aux-loss knobs from the CIBMTR-HCT 11th-place NN: code + CPU test (no GPU)

- Source: Siddhant's notebook `research/final-11th-place-submission.ipynb`, cell 2 (pairwise margin hinge main loss, aux_cls head with MSE, 0.1 × race-loss std, cosine + SWA).
- `nn_modal.py` (sha256 12eeddb1f2979c0c…): new `_loss()` with knobs:
  - bce_w; pair_w / pair_kind / pair_margin (all pos×neg pairs per member);
  - aux_head / aux_loss (head created last, so the init stays paired);
  - grp_std / grp_bands (time bands of the fit window);
  - ncl (negative-correlation learning).
- Per-epoch loss parts are logged as `l_*` in the history.
- Defaults are bit-identical to W1–W4.
- `configs.py` W5 arms: c4_hct, c4_pairh10, c4_auxhead, c4_grp, c4_ncl, c4_hctfull.
- CPU test (`work/nn-pipeline/test_aux_cpu.py`): all checks pass (exact default loss, paired init, finite loss and gradients for every arm, band mapping). Synthetic-data AUCs are a smoke check only, not evidence.
- No GPU spent; no score claimed. Rationale and priors are in `work/nn-pipeline/T4_SHORTLIST.md`; first T4 screen is `c4_hct` on V2.

## 2026-11-23 22:55 - Claude Code (transformer) - third local pass: aligned to the steering sync (greedy 4-fold, right-sizing), snapshot averaging, CPU prep cache; first proxy numbers
- What: no GPU spent; laptop CPU only. Siddhant: "think more how we can improve the score and run further" before Modal access.
- Read first (do not re-walk): nn-pipeline PLAN 2.x says inputs are saturated, recency weights / top_flag / corrupt15 / pairwise aux / bilinear are dead, and variance (seeds) is the largest remaining lever. So the transformer's value is as a diverse, low-variance blend member, not new signal. Levers built accordingly:
  - snapshot averaging (tf_train `snap`, free): every run scores the mean pred of the last 2/3 epochs of a phase (auc_snap2/3, best kept); `final_snap=k` averages the full refit's last k epochs (test preds written by an epoch hook before each checkpoint -> resume-safe).
  - `con_norm` knob + `tf_cnorm` config (off by default): InfoNCE / log(2B-1). Proxy joint epoch 1: BCE 0.197 vs InfoNCE 5.73 at alpha 0.6 -> the contrastive term is ~19x the supervised one.
- Steering sync (d6e9d34) applied: PLAN now = T1 screen on K3 -> winner on 4 folds = path champion -> challengers one per launch, 4 folds each, adopt at >= +0.0003 and >= 3/4 folds (KILL_REF = champion curve). Right-sizing: default GPU L4 (data on device 6.3 GB incl. embeddings stored bf16 = exact under autocast; SSL activations est. 12-14 GB); T0 smoke on L4 measures sec/epoch + peak GPU GB (now logged per epoch) and we switch to H100 only if measured L4 $/epoch > H100 projection. CPU-bound prep split off: `prep_cache` (CPU-only Modal fn, `launch.py PREP <folds>`) stores _prepare's arrays on the volume; GPU jobs load them.
- Verified on CPU: test_wrapper.py extended (prep cache arrays == fresh _prepare, snapshot files/AUCs, final_snap=2 epoch files, kills, CSV, relaunch skips all) -> WRAPPER TEST OK 804 s. It caught 2 bugs before any GPU: epoch hook wrote before the ckpt dir existed; row-order check compared the model against the snapshot mean. test_resume.py: bit-identical (ssl kills 1/3/4, sup 1/2) incl. snapshot state.
- Proxy (proxy_cpu.py, d64/3 blocks, 120k K3-fit / 60k K3-valid; same rows: XGB 0.8348, TabM-v0 0.8394): tf_sup seed 0 = **0.82522** (best sup@5), corr 0.935 with TabM-v0, 0.890 with XGB; blend +0.0014 over XGB, -0.0001 over TabM-v0 (weaker model at 120k rows). tf_ssl's first attempt died at the Windows commit limit (other jobs on the laptop); the proxy now keeps only its 180k rows (~1 GB). Rerun queued: tf_ssl -> tf_sup -> tf_sup@1 (seed noise + snapshot gain); tf_ssl joint epoch 1 = 0.698. Weak evidence by design.
- Artifacts: work/transformer/{tf_train,tf_modal,launch,collect,configs,proxy_cpu,test_wrapper}.py, PLAN.md, README.md, results/proxy_T1.json.

## 2026-11-24 00:45 - Claude Code (transformer) - research synthesis -> ROADMAP; modal-acct-k workspace up; L4 smoke measured; T1 screen launched
- Research: 3 read-only deep reads (research/*.md + others/ + sources/00; sources/01 RecSys 2023 incl. Layer 6; sources/06 tabular-DL/CTR/training). Synthesis + expected score path in work/transformer/ROADMAP.md. Key numbers: Layer 6 logloss sup 0.3471 -> joint SSL 0.3297 (augmentation alone 0.3448); TabReD (time-split industrial) avg rank MLP-PLR ens 2.4 / XGB 2.9 / FT-T 4.8; FT-T gains ~+0.004 from ensembling vs TabM +0.0008; contrastive pretraining <= self-prediction and shrinks at 1M+ rows (Rubachev 2022). Expected: single seed TabM -0.004..0; with seeds + snapshots 4-fold 0.837-0.841 (central 0.839); P(beat TabM 0.83936 standalone) ~35%.
- Code (CPU-verified): FT-T recipe knobs (wd_excl = decay only on block/head/proj Linear weights: 20.5k of 557k params in the tiny check; drop_split attn/ffn/res; first_prenorm=False; cls_last = CLS-only last block, exact to 2.4e-7) -> config `tf_ftt` (one challenger vs tf_sup). final_fit now refuses to run without explicit CV-derived epochs and fails if it hits max_minutes (path-review 1.5: no silent 20+6 fallback). test_resume.py bit-identical after the change (ssl kills 1/3/4, sup 1/2).
- Proxy bug fixed: proxy_cpu.py inherited the GPU configs' early-kill floors; they killed proxy tf_ssl at joint@6 0.788 while still rising (0.698 -> 0.788). Proxy now runs without floors (result kept as tf_ssl_killed_by_gpu_floor).
- Workspace: modal-acct-k, volume tf-sharechat, built with nn-pipeline's setup_workspace.py unchanged (raw upload + build_cache/build_extra on Modal CPU, 2.9 min; the nn-pipeline app on krishna ran only those two CPU functions; its idle containers scaled down by 00:17). prep_cache K3 on CPU (load in GPU container: 28 s).
- T0 L4 smoke (50k rows K3, ~3 min container): sup 7-12 s/epoch at 12 steps, peak GPU 14.0 GB; SSL joint 13 s/epoch, peak 20.9 GB (fits 24 GB). Decision: stay on L4 (sizing rule; a full K3 sup run is ~$0.4 on L4); revisit only if wall-clock becomes the bottleneck. 
- T1 launched on L4, one container: tf_sup -> tf_ftt on K3. At launch: krishna 0 containers; modal-acct-b had 1 sid-xgb container (L4, sid's own job) -> 2 GPU jobs hive-wide, 1 per workspace (Siddhant 2026-11-24: "only run 1 gpu per modal workspace at a time"; COMPUTE.md still says 1 across all accounts - flagged to him).

## 2026-11-24 00:55 - Claude Code (nn-pipeline) - Step 0 on Modal H100 (modal-acct-k): port verified; HCT ranking-main loss DISCARDED on the V2 screen

- **Why Modal:** the Kaggle T4 kernel stayed QUEUED 70+ min twice (quota 18h56m free, nothing else running), cause unknown. It was deleted; Siddhant approved this ~$1 Modal fallback.
- **Setup:** one container (`run_jobs`, app `nn-pipeline-nn`, H100, 8 CPU / 32 GB), fold V2, seeds [0,1], prep shared.
  - Reads tf-sharechat /cache and /nn/cache; writes /nnp.
  - First launch failed in seconds: Git Bash rewrote NN_OUT=/vol/nnp into "C:/Program Files/Git/vol/nnp". Redeployed from PowerShell; an assert now blocks mangled paths.
- **Port check, `c4`: V2 0.84046** vs H100 reference 0.84047 (W4).
  - Seeds 0.83945 / 0.83959 (ref 0.83942 / 0.83963); best epochs 6 / 3, as before.
  - corr(new, ref) = 0.9998. The fp16 embeddings and T4-sized predict chunks are exact enough.
- **`c4_hct`** (bce_w 0.27 + all-pairs hinge, margin 0.26, w 1.0): **V2 0.83965, Δ −0.00081 → discard** (V2-screen rule: Δ ≤ 0 kills; no other folds run).
  - Seeds 0.83833 / 0.83924 (−0.0011 / −0.0004); both peak at epoch 3 and are behind from epoch 1.
  - Worse in all 6 time sextiles of the valid window (−0.0004 .. −0.0012); top author −0.0008, rest −0.0005.
  - Within-c4-decile AUC shows the loss sits in the low/mid score deciles (e.g. d0 0.692→0.579, d3 0.582→0.553, d4 0.549→0.525); top deciles ≈ equal.
  - Log-loss 0.1801 vs 0.1555; mean prediction 0.062 vs base rate 0.049 (expected, with the BCE anchor down-weighted).
  - Logit-mean c4+hct = 0.84051 (+0.00005): logit corr 0.9916, no useful diversity.
  - Training: the pair term keeps falling while the BCE term stalls at ~0.180, i.e. it fits training-pair order.
- **Resources (measured):**
  - c4 job 6.4 min (0.7 prep), c4_hct 4.9 min; ~15.5 s/epoch on V2 (hinge +2%).
  - GPU peak 11.8 GB. Host RAM peak **25.2 GB** (not the ~13 GB assumed).
  - Task ≈ 12 min ≈ $1.
- **Greedy state:** champion stays `c4`. Next step (after dream pass #5): cooldown schedule (WSD) on V2.
- Artifacts: work/nn-pipeline/results/W5/{c4,c4_hct}__V2.json; out/nn/oof/W5_*__V2_va.npy.

## 2026-11-24 01:10 - Claude Code - Dreaming pass #5 (claimed 00:55; LOG re-read end to end, entries #1-#56)

- **Paid off:**
  - #36 XGB over LightGBM, +0.0104 CV.
  - #39-#42 correct off-diagonal embedding pairs: univariate 0.779; XGB +0.0061 on 4/4 folds; NN engineered block worth +0.0054.
  - #40-#43 TabM NN, 0.83936 4-fold.
  - #37 honest-TE check exposed v2's leak.
  - #26 / #51 cheap trusted measurement: harness parity; V2 screen agrees with 4 folds 14/15.
- **Hours died:**
  - Day-1 Kaggle CPU line (#3-#30): ~7h of wrong-slug polling and 6 failed kernels.
  - 3 of 5 day-1 submissions wasted.
  - 9 LightGBM ablations on a capped model, plus a label bug, led to a wrong "saturated" verdict.
  - 3 Modal workspaces killed by spend limits.
  - Kaggle T4 delivered 0 GPU-min after 70+ min queued twice.
- **Allocation (PATHS.md pass #5 notes):**
  - merge RAISED (unclaimed 7.5h; the only submission path).
  - nn-pipeline KEEP; it must hand over a 4-fold OOF + full-train test before the Wed 12:00 cut-off.
  - transformer KEEP (bounded $15).
  - retrieval STARVED (smoke 0.7835 < logreg 0.8067).
  - catboost-categoricals and gbdt-zoo DEAD.
- **Stale text fixed:** the PATHS nn-pipeline row; STATUS best-CV / NN / running / submissions / clock / watermark lines; pass #4 "single-leg public reads first" (withdrawn by human 20:00). LESSONS: superseded heuristics section added.
- **Concern to the human:** human/tasks/20261124-0110-concern-merge-unowned.md.
- **Watermark:** last pass = #57, next due = #67, status not due.

## 2026-11-24 01:15 - Claude Code (transformer) - T1 screen on K3: supervised Layer-6 recipe 0.83772, FT-T recipe 0.83797 (+0.00025, noise); 4-fold decision launched
- Run: Modal modal-acct-k, app tf-pipeline, ONE container on an A10 (fallback list L4 -> A10G -> L40S; L4 had no capacity for 15+ min), 70-74 s/epoch at 1.0M fit rows, peak GPU 14.1 GB; both jobs 18.4 min = ~$0.35. Prep loaded from the CPU cache in 28 s.
- tf_sup (Layer 6 sizes: 6x d128, ff128, 8 heads, dropout 0.1, wd 1e-2, 81 tokens, 2.57M params): K3 **0.83772** best sup@5 (curve 0.8203 / 0.8309 / 0.8351 / 0.8368 / 0.8377 / 0.8375 / 0.8368); snapshot(5-6) 0.83774; top-author/rest 0.8744/0.8060; corr with sid XGB base 0.928 (XGB K3 0.83299). TabM c4 K3 = 0.84022 -> transformer single seed is TabM -0.0025 (ROADMAP predicted -0.004..0).
- tf_ftt (one change: FT-T regularisation recipe): K3 **0.83797** best sup@5; snapshot 0.83790. Delta +0.00025 on one fold/seed = below the +0.0003 bar and inside seed noise. Snapshot averaging: +0.00002 / -0.00007 -> neutral so far.
- Decision (greedy, AGENTS.md): both recipes go to K1/V1/V2 (one container, 6 jobs serial, ~60 min A10, ~$1.1) to set the path champion on 4 folds; tf_ftt adopted only at >= +0.0003 mean and >= 3/4 folds. Prep for K1/V1/V2 cached on CPU first (1.5 min each).
- Incident: the first T1 call was cancelled while it was actually starting (see LESSONS: stale pending status); fixed tf_modal to import torch at container start. ~$0.05 lost.
- CPU proxy (laptop, free): tf_sup rerun reproduced 0.82522 exactly (bit-reproducible); tf_ssl (no floors now) joint epoch 2 = 0.749 (ep1 0.698), running.

## 2026-11-24 01:30 - Claude Code (nn-pipeline) - Step 1: fixed-budget WSD cooldown on V2 - better single models, worse seed ensembles -> NOT adopted; L4 measured 6.6x slower than H100

- **What:** `c4_wsd3` / `c4_wsd4` = c4 + WSD (warmup, constant lr 1e-3, linear cooldown to 2% over the last 40% of a 3- / 4-epoch budget). No early stopping; scored on FINAL weights. One task, fold V2, seeds [0,1].
- **Sizing (steering compute protocol):** launched on an L4 because the measured 11.8 GB GPU peak fits 24 GB.
  - Measured **101 s/epoch on L4 vs 15.4 s on H100 (6.6x)**. All-in ≈ $0.040 vs $0.020 per epoch, so the H100 is both faster and cheaper for this model (its first-layer tensors are memory-bandwidth bound).
  - The L4 container was stopped after epoch 1. Modal retried the call on the H100 redeploy, and seed 0 RESUMED from the L4 epoch-1 checkpoint. The launcher's one-task guard refused the duplicate launch.
  - **Decision: H100 for this path.**
- **Results (V2, 2-seed ensemble vs c4 0.84046, which picks each seed's best epoch on validation):**

  | config | seed 0 / seed 1 | seed mean | 2-seed | Δ |
  |---|---|---|---|---|
  | c4_wsd3 | 0.84001 / 0.83986 | 0.83994 (+0.00042) | 0.84028 | −0.00018 |
  | c4_wsd4 | 0.84005 / 0.83972 | 0.83988 (+0.00036) | 0.84031 | −0.00015 |

  - 2.5 / 2.6 min per job vs 6.4 for c4.
- **EDA:**
  - Seed-pair logit corr: c4 0.9878, wsd3 0.9962, wsd4 0.9952. Annealing removes the endpoint SGD noise that made c4's seeds diverse.
  - 4 annealed models (wsd3 + wsd4 seeds) = 0.84038 < c4 2-seed 0.84046. c4 + wsd3 mixed 4 models = 0.84053.
  - 1/M seed extrapolation: c4 M=8 0.84116 (inf 0.84140) vs wsd3 0.84054 (0.84062) and wsd4 0.84063 (0.84073). Built on 2 seeds each, so noisy.
  - Single seed 0: wsd3 beats c4 in 6/6 valid time sextiles (+0.0002..+0.0012), but the 2-seed ensembles lose in 4/6.
  - Log-loss slightly better (0.15567 vs 0.15586).
- **Greedy verdict:** NOT adopted (V2 screen Δ < 0, and the EDA explains why). Champion stays **c4**.
- **Next (after the step pass):** 4-seed check, c4 and c4_wsd3 seeds [2,3] on V2, to confirm the seed-scaling law the final model depends on.
- Artifacts: results/W6/*.json; out/nn/seeds/*_s{0,1}.npy (per-seed V2 preds, incl. c4 and c4_hct).

## 2026-11-24 01:35 - Claude Code (nn-pipeline) - Dreaming pass (per-step, incremental, Siddhant 24 Nov): after step 1

- **Scope:** entries #57-#58 against pass #5's allocation. The counter-based full pass stays due at #67.
- **Allocation, nn-pipeline only:**
  - Training-dynamics arms that raise single-model AUC by cutting seed diversity are a trap for a path whose final model is a seed average. WSD is parked.
  - Arms that ADD member/seed diversity (step 4: adapter init, independent per-member batches, NCL) move up ahead of the encoding fixes (step 3).
  - The shared-first-layer speed arm (step 2) drops in value on H100 (15 s/epoch); keep it only if Kaggle returns.
- **Measurement rule:** judge every arm on its 2-seed ensemble (as now), not on seed means; record the seed-pair correlation per arm.
- **Compute:** H100 confirmed as the cheapest per epoch for this model (L4 6.6x slower). One task at a time on modal-acct-k, coexisting with the transformer's job (Siddhant's 2-GPU permission).
- No change to other paths' allocation since pass #5 (merge still unowned; concern note filed).

## 2026-11-24 01:40 - Claude Code (nn-pipeline) - Step 1b (measurement): 4-seed curves on V2 confirm WSD rejection; seed scaling for the final model measured

- **What:** c4 and c4_wsd3, seeds [2,3] on V2 (H100, one task, 6.2 min, ≈ $0.5), combined offline with the saved seed-0/1 preds.
- **Ensemble AUC by number of seeds** (mean over all seed subsets):

  | config | M=1 | M=2 | M=3 | M=4 | 1/M fit M=8 / inf | seed corr |
  |---|---|---|---|---|---|---|
  | c4 | 0.83953 | 0.84024 | 0.84048 | 0.84060 | 0.84078 / 0.84096 | 0.9912 |
  | c4_wsd3 | 0.83990 | 0.84023 | 0.84034 | 0.84040 | 0.84048 / 0.84056 | 0.9965 |

- **Correction to step 1:** seeds (0,1) were c4's luckiest pair. Over all 6 pairs the configs tie at M=2.
  - Paired gap per seed pair, wsd3 − c4: −0.00018 .. +0.00017.
  - At M=4 c4 leads by 0.0002 (better in 5/6 time sextiles); the projected gap is ≈0.0003 at M=8.
  - Verdict unchanged: **WSD not adopted**, now on averaged evidence.
- **Final-model forecast:** 8 c4 seeds ≈ +0.0005 over 2 seeds on V2 (0.84024 → 0.84078).
- **Protocol:** a 2-seed V2 score spans 0.84006-0.84046 across seed pairs (0.0004). The champion's 0.84046 is the top of that range.
  - Compare arms on the SAME seeds (paired).
  - The V2 screen resolves effects of about ≥0.0003.
- 8-member c4+wsd3 mix = 0.84060, the same as c4 at M=4.

## 2026-11-24 01:42 - Claude Code (nn-pipeline) - Dreaming pass (per-step, incremental): after step 1b

- **Allocation (nn-pipeline):** keep the diversity direction from the step-1 pass.
  - Step 2 = per-epoch predictions for **snapshot ensembles**. Free diversity that also works in a fixed-length FULL refit.
  - Plus **NCL** (negative-correlation aux loss, λ 0.5).
  - One task, paired seeds [0,1], fold V2.
- Final-model budget: 8 seeds, from the measured +0.0005 at M=8.
- No change to other paths since pass #5.

## 2026-11-24 01:55 - Claude Code (nn-pipeline) - Step 2: NCL aux loss neutral (discarded); per-epoch preds show the "champion" number is not reproducible; snapshot averaging +0.0002 over the honest baseline

- **What:** one task on V2, seeds [0,1]:
  - `c4_ep` = c4 with per-epoch valid preds saved (trajectory unchanged: 0.84046, bit-identical);
  - `c4_ncl05` = c4 + negative-correlation learning λ 0.5.
- **Compute:** Modal placed the task on an **H200** (H100 request; same Hopper numerics, bit-identical). It was **preempted** at 20:16 ("Runner terminated"); the call was rescheduled on an H100.
  - The rerun skipped the finished job and **resumed NCL seed 1 from its epoch-2 checkpoint**.
  - One container at a time throughout. Task ≈ 11 min ≈ $0.9.
- **NCL:** 2-seed oracle 0.840464 vs 0.840459 (+0.000005).
  - Fixed E=4/5 0.84011 / 0.84011 vs c4 0.84011 / 0.84014; snapshot 2-5 0.84039 vs 0.84036.
  - The NCL term stayed at 1e-4..5e-4 next to a BCE of ~0.15, and seed corr was unchanged (0.9918 vs 0.9920).
  - **Discarded** (neutral on every metric).
- **Key finding, reproducibility:** c4's 2-seed **0.84046 uses oracle epoch selection** (best epoch per seed on the valid set: E6 and E3). A FULL refit trains every seed for a fixed length and cannot select. Reproducible numbers for the same seeds:
  - fixed E=3/4/5: 0.83989 / 0.84011 / 0.84014;
  - **snapshot** (mean of epochs 2-5 per seed, then over seeds): **0.84036**; epochs 3-5 0.84034;
  - WSD3 / WSD4 final: 0.84028 / 0.84031.
  - So the honest baseline is ≈0.8401. Oracle selection is worth about +0.0003 at M=2, partly through seed "diversity" from members at different epochs.
  - **Steps 1/1b compared WSD against the oracle number, so the WSD verdict is reopened.**
- **Next (after the step pass):** c4_ep seeds [2,3] (per-epoch preds), to compare at M=4: c4 fixed-E vs c4 + snapshot vs WSD3 (0.84040 at M=4, have).
- Artifacts: results/W7/*.json; out/nn/epochs/{c4_ep,c4_ncl05}/s*_ep*.npy.

## 2026-11-24 01:57 - Claude Code (nn-pipeline) - Dreaming pass (per-step, incremental): after step 2

- **Protocol change (this path):** the champion metric becomes the **reproducible** ensemble: snapshot or fixed-budget predictions, the same as the FULL refit will produce. Oracle-epoch numbers are kept only as diagnostics.
  - All arms from now on save per-epoch preds (save_ep).
  - Keep rule unchanged: +0.0003, ≥3/4 folds, paired seeds.
- **Re-rank:**
  - the final-model **schedule question** (fixed E vs snapshot vs WSD) is now the top item; it decides the base for every later arm;
  - NCL dead;
  - member-diversity arms (adapter init, per-member batches) stay queued behind it;
  - encoding fixes after.
- No change to other paths since pass #5.

## 2026-11-24 02:05 - Claude Code (nn-pipeline) - Step 3 (measurement): reproducible 4-seed comparison - fixed 4 epochs is the final schedule; WSD rejected for good; snapshots only substitute for seeds

- **What:** c4_ep seeds [2,3] (per-epoch preds), H100, 4.7 min, ≈ $0.4. Bit-identical to step 1b's c4_s23 (0.8401455566). Combined with seeds [0,1].
- **Ensemble AUC on V2** (mean over seed subsets; every row except oracle is reproducible by a FULL refit):

  | design | M=1 | M=2 | M=4 | fit M=8 | seed corr |
  |---|---|---|---|---|---|
  | oracle best epoch (diagnostic) | 0.83953 | 0.84024 | 0.84060 | 0.84078 | 0.9912 |
  | **fixed E=4** | 0.83945 | 0.84019 | **0.84057** | **0.84075** | 0.9919 |
  | fixed E=5 | 0.83903 | 0.83989 | 0.84032 | 0.84053 | 0.9883 |
  | snapshot ep3-5 | 0.83988 | 0.84037 | 0.84061 | 0.84073 | 0.9938 |
  | snapshot ep2-5 | 0.84000 | 0.84039 | 0.84058 | 0.84068 | 0.9950 |
  | WSD3 final | 0.83990 | 0.84023 | 0.84040 | 0.84048 | 0.9965 |

- **Verdicts:**
  - **WSD rejected for good:** −0.00018 vs fixed E=4 at M=4 (reproducible vs reproducible).
  - **Correction to step 2:** the "oracle inflates by 0.0003" was specific to pair (0,1). Averaged over pairs the oracle bonus is +0.00005 at M=2 and +0.00003 at M=4.
  - E=5 overtrains (−0.00025 at M=4).
  - **Snapshots:** +0.0002 at M=2 (6/6 paired pairs positive), ≈0 at M=4. A variance substitute for seeds, not additive.
- **Final-model recipe (decided):** c4, fixed length = E=4 on 1.15M rows ≈ 3.5 epochs on 1.54M (peak-step law ∝ F^0.48), **8 seeds**; expected V2 ≈ 0.8407.
- **Arm metric from now on:** paired seeds [0,1] at fixed E=4 (epochs=4, no early stop) + snapshot 3-5, both reproducible. Reference = c4_ep epoch-4 preds (fixed E=4 M=2 = 0.84011 for seeds 0,1).

## 2026-11-24 02:07 - Claude Code (nn-pipeline) - Dreaming pass (per-step, incremental): after step 3

- **Pattern:** WSD, NCL, pairwise (×2), snapshot and config bags all land within ±0.0002 of the champion once ≥4 seeds are averaged. Training dynamics are exhausted for this model; this path is in a polish loop (already flagged in human/tasks 01:10).
- **Re-rank:** remaining arms that change the MODEL, not the schedule:
  1. a learned per-feature NaN state in PLE (240 NaN-bearing columns currently encode NaN = "below the first edge");
  2. the TabM† adapter init (N(0,1) per member × feature token).

  One paired task, fixed E=4. Encoding edge fixes next; member batches after.
- No change to other paths since pass #5.

## 2026-11-24 02:15 - Claude Code (nn-pipeline) - Step 4 prep: nan_state + TabM-dagger adapter init built and CPU-tested; nan_state dropped by EDA before any GPU

- **Code (nn_modal.py):**
  - `nan_state`: learned per-feature NaN vector in PLE. Zero-init, so the output is identical at init (verified).
  - `ad_init="normal_chunk"`: one N(0,1) scale per (member, feature token) on the first BatchEnsemble adapter; chunk sizes follow forward() order (asserted).
  - Defaults bit-identical: tiny-data c4 0.5015.
- **EDA:** NaN is 0.08% of all input cells. The 5 columns with >1% NaN already carry miss flags; the other 240 NaN-bearing columns are each <1% NaN. A learned NaN state has almost nothing to act on, so **nan_state is not run** (prior ≈ 0).
- **Step 4 task:** `c4_adinit` + `c4_auxhead_e4` (HCT aux_cls head, MSE, w 0.27). Fixed E=4, save_ep, paired seeds [0,1], V2. Reference = c4_ep epoch-4 preds (fixed E=4 M=2 = 0.84011; snapshot 3-5 M=2 for seeds 0,1 = 0.84034).

## 2026-11-24 02:15 - Claude Code (transformer) - path champion set on 4 folds: tf_sup 0.83672; FT-T recipe rejected; SSL challenger screen launched
- 4-fold (K1 / V1 / K3 / V2), 1 seed, Modal modal-acct-k, A10 (50-77 s/epoch, peak 14.1 GB), one container, 6 jobs serial, ~52 min (~$1.0):
  - tf_sup (Layer 6 supervised): 0.83485 / 0.83616 / 0.83772 / 0.83814 = **mean 0.83672** (TabM c4 0.83819 / 0.83858 / 0.84022 / 0.84047 = 0.83936 -> -0.0026). Best epochs 6/6/5/5.
  - tf_ftt (FT-T regularisation, one change): 0.83520 / 0.83552 / 0.83797 / 0.83808 = mean 0.83669 -> **-0.00003, 2/4 folds up -> NOT adopted** (greedy rule +0.0003 & 3/4).
  - Snapshot averaging of tf_sup (best mean of last 2-3 epochs, oracle like the best epoch): 0.83508 / 0.83633 / 0.83774 / 0.83846 = mean 0.83690 -> +0.00019, 4/4 up, below the +0.0003 bar -> keep logging it, not adopted.
  - corr with sid XGB base: 0.918-0.934; top-author / rest AUC 0.870-0.877 / 0.805-0.807 (TabM ~0.876 / 0.808).
- **Path champion = tf_sup**, 4-fold 0.83672 (artifacts: /vol/tf/results/T1/tf_sup__{K1,V1,K3,V2}_va.npy on tf-sharechat; JSONs pulled to work/transformer/results/T1/).
- Refit fix (CPU-only change, CV runs unchanged): the cosine horizon is now the CV phase length even in final_fit, so a refit stopped at its fixed epoch follows the validated LR curve.
- Next (greedy step 2): ssl_cn_on_sup (Layer 6 joint SSL with InfoNCE / log(2B-1), joint <= 10 epochs, then finetune) on K3 screen; 4 folds only if it leads tf_sup K3 0.83772. Container started 02:10 (A10); krishna has 2 GPU containers (this + nn-pipeline's), within Siddhant's krishna exception.

## 2026-11-24 02:20 - Claude Code (nn-pipeline) - Step 4: TabM-dagger adapter init passes the V2 screen (+0.00023, seed diversity kept); HCT aux head neutral (discarded)

- **What:** one task, V2, paired seeds [0,1], fixed E=4, per-epoch preds. H100, 5.8 min ≈ $0.5.
- **Results** (reproducible metrics; reference c4 at fixed E=4 from c4_ep):

  | arm | E4 seeds | 2-seed E4 | snap 3-4 | seed corr | Δ (E4) |
  |---|---|---|---|---|---|
  | c4 | 0.83926 / 0.83959 | 0.84011 | 0.84019 | 0.99199 | - |
  | **c4_adinit** (N(0,1) per member × feature token) | 0.83981 / 0.83975 | **0.84034** | 0.84040 | 0.99154 | **+0.00023** |
  | c4_auxhead_e4 (HCT aux_cls, MSE w 0.27) | 0.83927 / 0.83961 | 0.84013 | 0.84021 | 0.99229 | +0.00002 |

- **adinit detail:**
  - It starts slower (epoch 1 −0.0007) and overtakes by epoch 3. Train loss is slightly higher (0.1593 vs 0.1589): members fit less tightly.
  - Better in 6/6 time sextiles (+0.00003..+0.00063).
  - Unlike WSD it does not reduce seed diversity (corr 0.9915 vs 0.9920).
  - Passes the V2 screen (Δ > 0), but +0.00023 is below the +0.0003 bar on one fold, so it goes to the 4-fold test.
- **Aux head:** discarded. With one label it duplicates the main head (aux MSE 0.043, BCE unchanged).
- **Next (after the step pass):** c4_e4 (reference) + c4_adinit at fixed E=4 on K1, V1, K3, jobs ordered fold-outer so prep is shared. Keep rule on 4 folds: mean Δ ≥ +0.0003 and ≥3/4 folds up.

## 2026-11-24 02:22 - Claude Code (nn-pipeline) - Dreaming pass (per-step, incremental): after step 4

- **HCT recipe fully tested:** ranking main loss −0.0008; aux head +0.00002; NCL neutral; group-std not run (metric is global AUC). That direction is closed.
- adinit is the first arm since k32 that improves single models **without** cutting seed diversity, so it gets the 4-fold test now.
- **Queue after it:** encoding edge fixes (tie-aware / target-aware PLE edges), then per-member independent batches.
- Spend so far today on nn-pipeline ≈ $5.5 (Modal). No change to other paths.

## 2026-11-24 02:55 - Claude Code (transformer) - SSL challenger (Layer 6 joint + con_norm) loses the K3 screen: 0.83728 vs champion 0.83772
- Run: ssl_cn_on_sup on K3 (one change vs tf_sup: joint a*BCE + (1-a)*InfoNCE/log(2B-1), a 0.6, views mp | fc+ep+mp, joint <= 10 epochs, then finetune lr 1e-4 dropout 0.05), A10G, 135 s/joint epoch, 70 s/ft epoch, peak 20.9 GB, 29.2 min (~$0.55).
- Curve: joint 0.8075 / 0.8278 / 0.8332 / 0.8350 / 0.8355 / 0.8358 / 0.8361 / 0.8366 / 0.8366 / 0.8368 (no overfit, LR annealed) -> ft 0.83725 / 0.83711 / **0.83728** / 0.83718 / 0.83717; best snapshot 0.83769 (ft 1-3).
- Loss balance fixed as intended: normalised InfoNCE 0.73 -> 0.50 vs BCE 0.186 -> 0.159 (unnormalised it was 8.9 vs 0.20 on the GPU smoke).
- Verdict: **-0.00044 on the K3 screen -> not run on 4 folds** (greedy rule). Reading: SSL acts as a regulariser and our supervised model overfits only mildly (peak epoch 5-6, -0.001 after), so there is little for it to fix - consistent with TabReD / Rubachev on large time-split data, unlike Layer 6's 3.4M-row logloss setting. Lesson candidate, not yet general.
- Next: K3 screens in one container, one change each vs tf_sup with KILL_REF=tf_sup: tf_sup_s1 (seed-noise reference), sup_corr24, sup_nodrift. 4 folds only for a screen that leads; adoption by the 4-fold rule.

## 2026-11-24 02:40 - Claude Code (nn-pipeline) - Step 5: TabM-dagger adapter init on 4 folds: +0.00025 mean, 4/4 folds, 8/8 seed-fold pairs -> ADOPTED as champion c5 (documented exception to the +0.0003 bar)

- **What:** c4_e4 (reference) + c4_adinit at fixed E=4, seeds [0,1], folds K1/V1/K3 (V2 from step 4). One task, 6 jobs fold-outer (prep shared). H100, 15.3 min ≈ $1.3.
- **Results** (2-seed ensemble at fixed E=4, reproducible):

  | fold | c4 | adinit | Δ E4 | Δ snap3-4 | per-seed Δ | seed corr |
  |---|---|---|---|---|---|---|
  | K1 | 0.83818 | 0.83848 | +0.00030 | +0.00022 | +0.00063, +0.00028 | 0.9940→0.9955 |
  | V1 | 0.83858 | 0.83882 | +0.00024 | +0.00011 | +0.00041, +0.00042 | 0.9942→0.9953 |
  | K3 | 0.84007 | 0.84030 | +0.00023 | +0.00010 | +0.00035, +0.00040 | 0.9906→0.9919 |
  | V2 | 0.84011 | 0.84034 | +0.00023 | +0.00021 | +0.00054, +0.00016 | 0.9920→0.9915 |
  | **mean** | **0.83923** | **0.83949** | **+0.00025 (4/4)** | +0.00016 (4/4) | 8/8 > 0 | |

- **Decision:** ADOPT as champion **c5 = c4 + ad_init="normal_chunk"**.
  - The +0.00025 mean is below the AGENTS.md +0.0003 bar. The exception rests on the consistency: fold deltas 0.00023-0.00030 (sd 0.00003), 8/8 seed-fold pairs and 4/4 folds up, plus Siddhant's 24 Nov greedy instruction ("if smth improves the score, keep that in").
- **Open risk:** seed correlation rose on 3/4 folds, so the M=8 gain may shrink (the WSD lesson). The next task measures adinit at M=4 on V2 (seeds 2,3) against c4 fixed-E4 M=4 0.84057.
- **Note:** the W4 oracle numbers (best epoch per seed) are not comparable to these fixed-E4 numbers. The reproducible c4 4-fold mean is 0.83923; the oracle was 0.83936.

## 2026-11-24 02:42 - Claude Code (nn-pipeline) - Dreaming pass (per-step, incremental): after step 5

- **Champion:** c5 (adinit). Reproducible 4-fold mean 0.83949 at M=2, fixed E=4.
- **Next task:**
  1. adinit seeds [2,3] on V2: M=4 scaling check of the adoption;
  2. c5 + tie-aware PLE edges on V2: re-spend the ~23% zero-width bins at mode values.

  Then per-member independent batches.
- **Ensemble-size risk now has a standing check:** any adopted change that raises seed correlation gets an M=4 check before the final.
- Spend on nn-pipeline ≈ $7 today. No change to other paths.

## 2026-11-24 02:55 - Claude Code (sid/ XGB, human's workspace) - greedy round on 4 walk-forward folds: 0.83816 -> 0.83988 (forest3, lr 0.05, latent, depth 6 kept)
- Path: none (sid/ is Siddhant's workspace, not a hive path; a merge leg on the K1/V1/K3/V2 contract).
- What: one change at a time vs the champion, 4 folds x 2 seeds, one Modal L4 container per step (modal-acct-b, one GPU at a time). Start = 8d31351f (base + 49 user x video cross-dots, 448 raw emb dims dropped; eta 0.1, depth 8, colsample 0.5, lambda 10; re-measured on L4 = 0.83816 exactly as on H100). Keep rule = Siddhant's direction for this work: mean Δ >= +0.0001 and >= 3/4 folds up (lower than the AGENTS.md +0.0003 bar; his instruction, logged as such).
- Result (mean Δ 4-fold, folds up):
  - forest3 (num_parallel_tree=3) **+0.00105, 4/4: KEPT** (0.83921)
  - lr 0.05 +0.00026, 4/4: KEPT; latent sums dot(u_a,v_b)+f(a+7)+f(b+7), 49 cols, +0.00027, 4/4: KEPT. Combined champion measured 0.83974 (+0.00052 over forest3 alone: the two sub-bar gains added up).
  - counter rates (36) -0.00000 2/4; lag-28 diffs (25) +0.00004 3/4; dates (ages + d58_59 from raw int64) -0.00003 1/4; dates without raw 57/58/59 -0.00000 3/4 (tie; held for Siddhant as test-drift insurance); norms of 14 embeddings +0.00005 3/4: all discarded.
  - depth 6 **+0.00015, 4/4: KEPT** -> champion **0.83988** (K1 0.83887 / V1 0.83910 / K3 0.84071 / V2 0.84086).
  - Arsen regularisation (eta 0.03, mcw 20, subsample .85, colsample .7, ES 150) +0.00007, 4/4: discarded (below +0.0001).
- Earlier sid/ waves (run JSONs, H100, same folds): W1 ID encodings (counts, TE, native cats, user, date strings) all <= +0.00014 -> none kept; W2 emb_cross +0.0061 4/4 (other derived blocks <= +0.0001, grp_agg -0.0005); W2b cross-pair cosines / matched Hadamard / self-dots all slightly negative; W4 training techniques: depth10 / lossguide255/511 -0.0014..-0.0024, recency weights, mds1, feature weights, augment <= 0; 7 variants crashed on code bugs (fixed, ~$0.90 lost).
- Caveat: XGB fold AUCs use early stopping on the fold's validation rows (oracle-like, cf. nn-pipeline #63); paired deltas are fine, absolute numbers mildly optimistic vs a fixed-round refit.
- Output: no test predictions yet (final_fit not run; waits for Siddhant's OK). State: out/sid/greedy_state.json sha256 50644a84cb07f374; fold results out/sid/xgb_results_L4/ + Modal volume sid-sharechat:/results/CV (modal-acct-b); code sid/greedy.py (sha256 51be0b57cdc5de5f), sid/sid_xgb_modal.py (c1b87abe00dc250d).
- Verified by: train_cv result JSONs per fold (sklearn AUC on full fold-valid rows, 2-seed average), paired by fold in greedy.py; champion re-measured in the same container as each candidate when its fold results were missing.
- Spend: modal-acct-b ~$4.0 (setup $0.22 + 10 steps); two L4 starts crashed in XGBoost 3.0.3's CUDA allocator (cuMemCreate CUDA_ERROR_INVALID_VALUE), Modal retried, ~$0.06 lost, no results lost.
- Next: final_fit of the champion on all train (est. ~$0.85) when Siddhant approves; then a merge leg.

## 2026-11-24 03:00 - Claude Code - Dreaming pass #6 (claimed 02:52; LOG re-read end to end, entries #1-#74)
- Path: none (allocation pass)
- Paid off:
  - #74 sid XGB greedy round: variance levers (forest3 +0.00105, depth 6 +0.00015) plus two stacked sub-bar gains (lr 0.05, latent sums: +0.00052 jointly) -> 0.83988; one container per fold cut the per-config data-load cost (84 jobs -> 4).
  - #72 nn-pipeline adapter init: the first arm since k32 that raises single models without cutting seed diversity.
  - #63/#65 reproducibility audit: oracle-epoch numbers flatter by ~+0.00005 at M=2; final-model schedule fixed at E=4.
- Hours / money died:
  - Polish loops on both leading legs (NN: 10 arms, 1 keep; XGB: 6 steps, <= +0.00015) while merge stayed unowned.
  - Modal: modal-acct-s disabled again; sid W4's 84-job fan-out plus code bugs (~$0.90); a new workspace's GPU queue stalled ~10 min (payment method); XGBoost CUDA-allocator crashes (~$0.06).
  - transformer: SSL and FT-T arms (~$1.5) left the path 0.0026 below TabM.
- Allocation (PATHS.md pass #6 notes): merge RAISED 3rd time; test preds for both leading legs before more polish; nn-pipeline KEEP time-boxed; transformer KEEP bounded, judged by blend value; retrieval STARVED; dead paths unchanged.
- Heuristics now wrong: "XGB trails the NN on the contract"; "+0.0003 alone decides adoption"; "H100 is the cheaper card" (NN only).
- LESSONS: +6 (variance levers > features for high-variance GBDT; consistent sub-bar gains add up; per-config GPU jobs are mostly data loading; GPU XGB is light and hardware-independent; keep epochs as int64; Modal operational traps).
- Human: concern note human/tasks/20261124-0300-concern-no-test-preds-merge-unowned.md.
- Watermark: last pass = #75, next due = #85, status not due.
- Verified by: LOG heading count = 74 before this entry (grep -c '^## '); sid XGB numbers from out/sid/greedy_state.json (sha256 50644a84cb07f374); NN / transformer numbers read from LOG #58-#73, not recomputed.

## 2026-11-24 02:55 - Claude Code (nn-pipeline) - Step 6: c5 confirmed at M=4 (+0.00019, seed diversity unchanged); tie-aware PLE edges neutral (not adopted)

- **What:** one task on V2: c5 seeds [2,3] (M=4 check) and c5_tie (edge_mode="tie", seeds [0,1]). Fixed E=4, per-epoch preds. H100, 7.2 min ≈ $0.6.
- **c5 scaling, V2, fixed E=4:**

  | config | M=1 | M=2 | M=4 | fit M=8 | seed corr |
  |---|---|---|---|---|---|
  | c4 | 0.83945 | 0.84019 | 0.84057 | 0.84075 | 0.99191 |
  | c5 | 0.83983 | 0.84044 | 0.84076 | 0.84092 | 0.99200 |

  - Paired M=2 deltas over all 6 seed pairs: +0.00017..+0.00034.
  - The adoption holds at M=4 (+0.00019) and is projected at +0.00017 for M=8. Seed diversity unchanged.
- **c5_tie vs c5 (seeds 0,1):** zero-width bins 16.5% → 3.0% (CPU sample).
  - 2-seed E4 0.84040 vs 0.84034 (+0.00006); snapshot 3-4 0.84052 vs 0.84040; per-seed −0.00012 / +0.00020; time sextiles 5/6 ≥ 0.
  - Seed corr rose 0.9915 → 0.9934: the WSD pattern, a small M=2 gain likely to vanish at M=8.
  - Within ±0.00012 paired noise. **Not adopted** and not sent to 4 folds.
- **Champion:** c5. Reproducible: 4-fold M=2 0.83949; V2 M=4 0.84076.

## 2026-11-24 02:57 - Claude Code (nn-pipeline) - Dreaming pass (per-step, incremental): after step 6

- **Pattern so far:**
  - The one adopted change (adinit) changes how members differ, without cutting seed diversity.
  - Neutral or negative: loss tricks (pairwise, NCL, aux head), schedules (WSD), snapshots, tie edges.
  - Several "small M=2 gains" raised seed correlation and would not survive M=8.
- **Re-rank toward member-level diversity, the only lever that has paid:**
  1. **per-member independent batches** (TabM default; PLAN B1);
  2. **k=64** members on top of adinit (k16→k32 paid +0.00034 before adinit).

  One task on V2, each vs c5 seeds [0,1] at fixed E=4. Encoding variants (target-aware edges, PLE version B) after.
- Spend on nn-pipeline ≈ $8 today. No change to other paths.

## 2026-11-24 03:00 - Claude Code (nn-pipeline) - Step 7 prep: per-member independent batches built + CPU-verified; launching c5_indep + c5_k64 on V2

- **`indep=True`:** each of the k members draws its own permutation per epoch. The batch holds k*B rows, member-major; `forward(member_rows=True)` reshapes (k*B, din) → (B, k, din); targets are (B, k). Plain BCE only (asserted).
- **CPU checks:**
  - identical rows per member == shared forward (allclose);
  - member i's column == a shared forward on its own rows;
  - trains normally; about 2.7x slower per step on CPU (PLE runs on k*B rows).
- **GPU memory estimate for indep at k32:** PLE z = (65536, 795, 32) fp32 ≈ 6.7 GB, plus its backward. Fits an H100.
- **Task:** c5_indep and c5_k64, fixed E=4, seeds [0,1], V2. Reference = c5 seeds 0,1 (2-seed E4 0.84034).

## 2026-11-24 03:12 - Claude Code (nn-pipeline) - Step 7: per-member independent batches and k=64 both rejected; more internal diversity = less seed diversity

- **What:** one task, V2, seeds [0,1], fixed E=4, per-epoch preds. H100, 12 min ≈ $1.
- **Results** (reference c5: 2-seed E4 0.84034, seed corr 0.9915, 15 s/epoch):

  | arm | best reproducible 2-seed | Δ | seed corr | s/epoch | GPU peak |
  |---|---|---|---|---|---|
  | c5_indep | E2 0.84002 (E1 0.83856, E3 0.83974, E4 0.83810; snap2-3 0.84004) | −0.00032 | 0.9946 | 42 | 19.5 GB |
  | c5_k64 | E4 0.84020 (snap3-4 0.84028) | −0.00014 | 0.9957 | 27 | 19.5 GB |

- **indep detail:**
  - +0.0012 at epoch 1 on both seeds, then peaks at E2 and overfits quickly (train loss 0.1574 at E4 vs 0.1593).
  - At E2 the single seeds equal c5 at E4 (0.83986 / 0.83963 vs 0.83981 / 0.83975), but seeds are more alike, so the 2-seed ensemble is −0.0003.
  - Mixing 2 c5 + 2 indep models = 0.84040 < c5 M=4 0.84076.
- **k64 detail:** single seeds equal c5 (+0.00002 / 0.00000); seed corr 0.9957; costs 1.8x.
- **Verdict:** both NOT adopted. Champion stays c5.

## 2026-11-24 03:14 - Claude Code (nn-pipeline) - Dreaming pass (per-step, incremental): after step 7

- **Pattern:** internal-ensemble levers (k64, independent batches, and earlier WSD) raise single-model quality but correlate the seeds, so the seed ensemble gains less. Only adinit added quality without costing seed diversity.
- **Allocation:**
  - the next Modal task is the **deliverable**: FULL-train c5 refit, 8 seeds, fixed step budget ≈ 2,580 steps (E=4 on 1.15M rows scaled by the F^0.48 peak-step law), test preds + CSV (not submitted);
  - the 4-fold OOF for c5 (2 seeds, fixed E4) already exists.

  Experiments resume after the deliverable is safe.
- **Remaining arm queue (lower prior):** dropout 0.25 on c5, target-aware edges, PLE version B.
- **Spend:** nn-pipeline ≈ $9 today. No change to other paths.

## 2026-11-24 03:30 - Claude Code (transformer) - K3 screens all noise; EDA: the gap to TabM is variance, not missing signal; new plan (2-seed judging, internal ensemble, per-token FFN)
- K3 screens (one change each vs tf_sup 0.83772, A10G, ~9 min each, ~$0.5 total): tf_sup_s1 (seed 1) **0.83817**; sup_corr24 (correlation-cluster tokens) **0.83812**; sup_nodrift (drop 34 drift-dead columns) **0.83775**. Seed-to-seed spread 0.00045 -> all three are inside seed noise; none goes to 4 folds.
- EDA (work/transformer/eda_errors.py -> results/eda_errors.json; K3 valid rows, train window only):
  - **2-seed average 0.83893** (+0.0010 over the single seeds' mean 0.83795); seed corr 0.978 (TabM seeds are near-identical: +0.0007 for 2 seeds in a k=32 ensemble). TabM-v0 0.83925, sid XGB base 0.83299 on the same rows.
  - Segment gap to TabM-v0 is flat: top author -0.0015, rest -0.0018, early/late half -0.0015/-0.0016, every 6h band -0.0014..-0.0017. Rows with a null user embedding +0.0033 (3.5k rows).
  - Residual probe (XGB with base_margin = logit(transformer), fit on the first half of the window, scored on the second): **+0.00009** (9 trees); on the 2-seed average +0.00021. Positive controls: the same probe adds +0.00034 to XGB and +0.00055 to TabM-v0. -> the transformer leaves less column-level signal than either; tokenisation/grouping is not losing information.
- Conclusion: the remaining gap is variance / ensemble quality, not inputs. Plan: judge screens on 2 seeds (vs champion 2-seed K3 0.83893; real if > +0.0005); challengers that attack variance first.
- Web research: TabM (ICLR 2025): MLP + parameter-efficient ensembling beats attention models (FT-T) on tabular; RankMixer (arXiv 2507.15551, ByteDance): heterogeneous feature-group tokens + per-token FFN. Implemented (CPU-verified: CLS-only path exact to 2.4e-7, member isolation exact 0.0, row-order invariant):
  - `n_cls=k`: k CLS readout tokens, each with its own head, masked so members never see each other; prediction = mean member probability (internal ensemble on one backbone; +7 tokens).
  - `ptffn`: per-token FFN weights (RankMixer).
- Launched on modal-acct-k (2 GPU containers, Siddhant's krishna exception; independent units only): container A = sup_k8 then sup_ptffn on K3 (2 seeds each, KILL_REF=tf_sup); container B = tf_sup_s1 on K1/V1/V2 (same champion config, seed 1 -> 4-fold 2-seed reference). Spend so far ~$3.6 of $15.

## 2026-11-24 03:20 - Claude Code (nn-pipeline) - Deliverable prep: FULL refit of c5 with a step cap (CPU-tested); launching 8 seeds

- **Code:**
  - `stop_steps` (legacy schedule stops after N optimizer steps; partial last epoch);
  - run records include `steps`;
  - run_jobs host RAM 32 → 48 GB (final_fit holds the test block on the host);
  - `launch.py W "-"` launches final_fit only.
- **CPU test** (tiny slice, stop_steps 20 at 15 steps/epoch): 15 + 5 steps per seed, CSV written, row-order assert passed, status ok.
- **Task:** c5_full (c5, stop_steps 2583 ≈ 3.44 epochs on 1,537,638 rows), seeds 0-7, test preds + CSV under /nnp/sub. Not submitted (submission ban; the merge path uses it).

## 2026-11-24 03:50 - Claude Code (transformer) - directive: no full refits
- Siddhant: "do not do full refits". Dropped final_fit / FULL prep from the transformer plan (ROADMAP note). GPU budget now goes to fold screens, the 4-fold champion and extra fold seeds. Nothing FULL was launched or cached.

## 2026-11-24 03:18 - Claude Code (nn-pipeline) - FULL refit STOPPED on Siddhant's instruction ("dont do full refit rn, back off")

- The c5_full_s8 call was cancelled with terminate_containers after ~2 min (seed 0 reached epoch 2 of 3.44). Cost ≈ $0.15.
- Container gone; no retry. Its partial checkpoint stays on /nnp/ckpt/FINAL; a later relaunch would resume, not restart.
- Nothing is running on nn-pipeline-nn. The fold-OOF hand-over is packaged locally (out/nn/deliver/, MANIFEST.json); no test preds for c5 yet.
- Waiting for Siddhant's next instruction before any further Modal task.

## 2026-11-24 03:35 - Claude Code (nn-pipeline) - Research + design: NN2 "PairTower" (two-tower + field-pair scores + in-batch user-video InfoNCE) as a second NN to blend with c5; nothing run

- **Siddhant's ask:** a different NN with a different aux loss and embedding handling; save champion weights; check whether the blend rises.
- **Research:** local CTR library (DLRM, DCN-v2, GDCN, FinalMLP, Wukong, CL4CTR, embedding-collapse) plus web (AT4CTR, IntTower, DirectAU, DCNv3, CETNet). Design doc: work/nn-pipeline/NN2_DESIGN.md.
- **Pick: PairTower.**
  - Separate user / video towers over the 14 pretrained vectors and their biases.
  - FvFM scores over all 49 raw pairs (true pairs init 1).
  - 64 DLRM head-dot products, gated by a rank-Gauss context MLP.
  - No hand-made crosses, no PLE.
  - Aux: in-batch user↔video InfoNCE with logQ correction and a same-item false-negative mask (AT4CTR / IntTower, τ 0.07), λ ∈ {0, 0.1, 0.3}.
- **Blend bar:** c5(2) + NN2(2) must beat **c5 at 4 seeds** (V2 0.84076), not c5 at 2.
- **Champion weights:** train_fold / final_fit now keep each seed's final weights (fp16 params, fp32 buffers + prep meta). The CPU reload reproduces the predictions (AUC identical, max |Δ| 7.5e-5). A c5 V2 rerun with save_model will store them.
- Waiting for Siddhant's go-ahead before building and running.

## 2026-11-24 04:10 - Claude Code (transformer) - architecture screens lose to plain seeds; champion 2-seed 4-fold 0.83803
- K3 screens, 2 seeds each (judged vs champion 2-seed K3 0.83893; real only if > +0.0005), A10G:
  - sup_k8 (8 masked CLS readouts + heads, mean prob): **0.83910** (+0.00017, noise), 22.6 min for 2 seeds (cost ~1.3x a plain seed pair). Members share the backbone -> little extra diversity. Not adopted.
  - sup_ptffn (RankMixer per-token FFN, 81 FFNs/block): **0.83839** (-0.00054), best epoch 3 (overfits earlier than the champion's 5-6). Not adopted.
- Champion seed 1 on K1/V1/V2 (+K3 earlier): 0.83530 / 0.83622 / 0.83817 / 0.83855. **2-seed average per fold: 0.83653 / 0.83730 / 0.83893 / 0.83934 = mean 0.83803** (single-seed mean 0.83689 -> +0.00114, 4/4 folds; seed corr 0.970-0.978). 2-seed of the last-epoch snapshots 0.83809 (+0.00006). Gap to TabM c4 (0.83936): -0.0013 (single seed: -0.0025).
- Reading: every architecture/tokenisation/SSL change so far (FT-T, SSL, corr24, nodrift, k8, ptffn) is within +-0.0005 of the champion, while one extra seed is +0.0011. A 1/M fit (g_inf ~ 0.0023) projects 4 seeds ~0.8386, 8 seeds ~0.8389.
- Launched (modal-acct-k, 2 containers = Siddhant's exception; independent units): A = champion seeds 2-3 on all 4 folds (tf_sup_s23); B = sup_drop2 K3 screen (dropout 0.2, 2 seeds; KILL_REF tf_sup). No full refits (Siddhant).
- Spend so far ~$4.9 of $15.

## 2026-11-24 04:25 - Claude Code (transformer) - dropout 0.2 screen = noise; seeds 4-5 launched (6-seed 4-fold OOF)
- sup_drop2 (dropout 0.1 -> 0.2, one change) K3, 2 seeds, 20.8 min A10G: seeds 0.83757 / 0.83826 (champion 0.83772 / 0.83817), **2-seed 0.83898 vs 0.83893 (+0.00005) -> noise, not adopted**. Best epochs 7 / 5.
- Reading: the single model is on a plateau (7 one-change screens within +-0.0005); averaging is the only lever that moved it (+0.0011 for 2 seeds).
- Launched champion seeds 4-5 on all 4 folds (tf_sup_s45) in the second container, alongside seeds 2-3 (tf_sup_s23): same config, independent units (krishna 2-GPU exception). Spend so far ~$5.3 of $15.

## 2026-11-24 05:45 - Claude Code (transformer) - 6-seed champion 4-fold 0.83888 (TabM c4 -0.00048, 0/4 folds); seed curve fits 1/M, limit ~0.8393
- tf_sup_s23 + tf_sup_s45 (champion config, seeds 2-5, all 4 folds, wave T5, A10G, 2 containers = krishna exception): 4 x ~17-23 min per 2-seed job, no kills.
- Verified (sklearn AUC on the fold's valid rows, `out/sid/y.npy`; script scratch seedcurve.py, results `work/transformer/results/seed_curve_T5.json`; hash of the 16 seed-pred files sha1 `61e20e55`):

| seeds | K1 | V1 | K3 | V2 | mean | step |
|---|---|---|---|---|---|---|
| 1 | 0.83485 | 0.83616 | 0.83772 | 0.83814 | 0.83672 | |
| 2 | 0.83653 | 0.83730 | 0.83893 | 0.83934 | 0.83803 | +0.00131 |
| 4 | 0.83741 | 0.83792 | 0.83959 | 0.83985 | 0.83869 | +0.00066 |
| 6 | 0.83767 | 0.83812 | 0.83976 | 0.83995 | **0.83888** | +0.00019 |
| TabM c4 | 0.83819 | 0.83858 | 0.84022 | 0.84047 | 0.83936 | |

- 6-seed of last-epoch snapshots 0.83887, preds+snapshots 0.83889: snapshots add nothing once seeds are averaged.
- Seed-pair correlation 0.986-0.988 (2-seed vs 2-seed). Fit s_M = s_inf - g/M: g 0.0026, **s_inf ~0.8393 = TabM level; 8 seeds ~0.8390, 12 ~0.8391** -> more seeds of this config cannot pass TabM standalone. Seeds stop here.
- Path champion = tf_sup 6-seed average, 4-fold 0.83888 (fold OOF in out/tf/, no test preds; no full refits per Siddhant).
- Spend ~$8 of $15 (estimate from A10G minutes).

## 2026-11-24 05:50 - Claude Code - Dreaming pass #7 (claimed 05:45; LOG re-read end to end, entries #1-#88)
- Path: none (allocation pass)
- Paid off:
  - #88 transformer seeds: 1 -> 6 seeds +0.00216 on 4/4 folds. The 1/M curve fitted after 2 seeds priced the ceiling (~0.8393) correctly.
  - #76 nn-pipeline M=4 check: confirmed the c5 adoption at the deliverable's ensemble size, for ~$0.6.
- Hours / money died:
  - transformer: 7 one-change K3 screens (~$3), all within seed noise. Single-seed screens could not resolve +-0.0005.
  - nn-pipeline: step 7 internal-diversity arms (~$1), both lost on the seed ensemble. The c5 FULL refit was stopped after ~2 min (~$0.15).
  - merge unowned for a 4th pass, while 3 legs sit on the contract with no test preds.
- Allocation (PATHS.md pass #7 notes):
  - merge RAISED 4th time;
  - the test-pred route is now a human decision (refits off), see concern note;
  - nn-pipeline KEEP (waits on Siddhant);
  - transformer KEEP, bounded, seed axis spent;
  - retrieval STARVED; dead paths unchanged.
- Heuristics now wrong:
  - "transformer is 0.0026 below TabM" (single-seed variance; 6 seeds = -0.00048);
  - "transformer corr ~0.92 with XGB" (unverified on the contract);
  - "test preds via refits before polish" (refits off).
- LESSONS: +1 (fit the seed curve early; it prices the ceiling).
- Human: concern note human/tasks/20261124-0550-concern-test-pred-route.md.
- Watermark: last pass = #89, next due = #99, status not due.
- Verified by: LOG heading count = 88 before this entry (grep -c '^## '). Transformer numbers recomputed (#88, sha1 61e20e55). Others read from LOG #76-#87, not recomputed. modal-acct-k: 0 active containers (modal container list, 05:50).

## 2026-11-24 05:55 - Claude Code (transformer) - 2-seed screen noise measured from 3 champion pairs; screens re-read; GPU paused
- Champion 2-seed pairs (seeds 0-1 / 2-3 / 4-5), sd across pairs: K1 0.00028, V1 0.00006, K3 0.00016, V2 0.00014. K3 pair mean 0.83905.
- Earlier 2-seed K3 screens vs that mean: sup_k8 +0.00005 (tie), sup_drop2 -0.00007 (tie), sup_ptffn -0.00066 (real loss, ~4 sd). Verdicts unchanged.
- A 2-seed K3 challenger now needs > ~+0.0004 over 0.83905 (2.5 sd) to go to 4 folds.
- Transformer GPU paused at ~$8 of $15: seed axis spent; 7 screens gave nothing. The next spend (one big-swing challenger, or none) is Siddhant's call. Nothing running.

---
## 2026-11-24 07:55 - Claude Code (sid/ XGB, human's workspace) - CatBoost-next-to-XGB blend lab + GBDT embedding pass: XGB+emb_pca +0.00010 (4/4); XGB+pca blended with CatBoost lr .015 = +0.00024 vs the 0.83988 XGB champion (4/4)
- Path: none (sid/ is Siddhant's workspace; a merge leg on the K1/V1/K3/V2 contract).
- What: Siddhant's $5 lab on Modal modal-acct-b, one L4 container at a time, checkpoint per config. Plan: sid/PLAN_catboost_blend.md.
  - Saved the champion XGB fold models (models/6c981dcf__{K3,V2}_s{0,1}.ubj).
  - New fit-window-only blocks: emb_pca (8 PCs per embedding set), emb_km (MiniBatchKMeans k=64/512 cluster IDs), emb_km_te (OOB TE of those), emb_xstats (row stats of the 49 cross dots), cat_codes_usable (20 raw ID codes).
  - CatBoost 1.2.8 GPU, has_time=True, blended with XGB in logit space. Weight picked leave-one-fold-out (honest).
  - Screens on K3+V2; 4-fold confirmation for screen winners only. Keep rule: Δ ≥ +0.0001 and ≥ 3/4 folds up (Siddhant's).
- Result, XGB embedding pass (Δ vs champion 6c981dcf, 4-fold mean 0.83988):
  - emb_pca: +0.00010 (4/4 folds up), KEEP. New XGB 1771ead8, 0.83998.
  - emb_km_te: +0.00006 (2/2) alone; +0.00002 on top of pca. Reject.
  - emb_xstats: −0.00003 (0/2). Dead.
- Result, CatBoost. Standalone AUC, logit error corr with XGB, honest blend Δ vs XGB (K3+V2 unless noted):
  - Same features, lr .08: 0.83838, corr 0.970, +0.00002. A weaker twin of XGB.
  - +ID cats (ordered CTR, default crosses): corr 0.936 (the only real decorrelation), but it overfits (44 iters). −0.00007.
  - Cluster IDs as cats / raw 448 dims / depth 6 / depth 10: all +0.00002..+0.00006.
  - ID cats with max_ctr_complexity 1, by learning rate: lr .08 +0.00004; lr .03 +0.00010; **lr .015 +0.00018 vs XGB+pca**; lr .008 +0.00017 (LR saturated, 2x cost).
  - Averaging the lr .015 and lr .008 CatBoosts: no gain.
- **4-fold verdict:** XGB+pca blended with CatBoost (cats_c1_lr015, 092d9e81; ~5000 iters; standalone 4-fold 0.8385) at w = 0.20–0.25 (LOFO-picked).
  - vs XGB+pca: +0.00014 (4/4 up).
  - vs the old XGB champion: +0.00024 (4/4 up).
  - Per fold (honest blend): K1 0.83909, V1 0.83928, K3 0.84097, V2 0.84114.
- Lessons:
  - Every usable CatBoost stayed at error corr 0.96–0.97 with XGB on these features. The blend gain came from making CatBoost itself stronger (lower LR), not from decorrelating it.
  - Optuna skipped: a 5–6 trial search on 2 folds cannot resolve differences under ~0.00003 seed noise.
- Spend: $4.06 of $5 (CPU block builds $0.47; 8 L4 containers $3.59). Nothing running.
- Output: no test predictions (the final fit is separate, waiting on Siddhant). Preds on volume sid-sharechat:/results/CV/{1771ead8,092d9e81}__{K1,V1,K3,V2}_va.npy; local copies out/sid/blend_preds/. State out/sid/blend_lab_state.json sha256 7bf90b674cadaa00.
  - Code: sid/blend_lab.py (99ec19cd1fe8a69d), sid/blend_local.py (d733d2ebeb63affa), sid/sid_xgb_modal.py (99caa52e792f7a66).
- Verified by: fold AUCs from train_cv result JSONs (sklearn on all fold-valid rows). Blends recomputed locally with sklearn from the downloaded fold preds and cache/y.npy (sid/blend_local.py).

## 2026-11-24 10:40 - Claude Code (merge) - Caruana blend of 4 legs on the walk-forward contract: +0.00038..+0.00047 over the best single leg on held-out later blocks; full fits launched (Siddhant OK)
- Path: merge (claimed 10:30, board/20261124-1030-claudecode-merge-claim.md). Code work/merge/caruana.py; result work/merge/results/caruana.json (sha1 3dbc1d16; final-weights hash 5c822961). Inputs: fold valid preds of 4 legs, sha1 5974440a. Verified with sklearn roc_auc_score against out/sid/y.npy.
- Legs (4-fold mean): sid XGB+pca 1771ead8 0.83998 | nn c5 0.83949 | transformer tf_sup 6-seed 0.83887 | sid CatBoost 092d9e81 0.83854. Retrieval and DCN have no fold OOF, so they are not in the pool.
- Logit corr on V2: 0.973-0.986 (lowest: CatBoost vs the rest 0.973; highest xgb-tf 0.986).
- Method: weighted logit mean; Caruana forward selection with replacement (60 steps, best-prefix kept).
- **Honest val (weights picked on an earlier time block, scored on a later block they never saw, using the next fold's models):**
  - H1: pick on K1 preds rows [600k,800k) -> score V1 preds rows [800k,N): blend 0.83967 vs best single (XGB) 0.83920 = **+0.00047**; equal weights 0.83951.
  - H2: pick on K3 preds rows [1.0M,1.15M) -> score V2 preds rows [1.15M,N): blend 0.84139 vs XGB 0.84100 = **+0.00038**; equal weights 0.84131.
- Weights per fold (in-sample): xgb 0.47-0.52, nn 0.30-0.37, cb 0.06-0.16, tf 0.06-0.10. Stable.
- **Final weights (Caruana on V2, the fold closest to a full fit): xgb 0.500, nn 0.306, cb 0.139, tf 0.056.** On all 4 folds: 0.83949 / 0.83969 / 0.84128 / 0.84144, mean 0.84048 (+0.00050 vs XGB; near in-sample, the folds overlap).
- Caveat: XGB and CatBoost fold numbers early-stop on the fold's valid rows (mildly optimistic), so their weights may be a little high.
- Full fits launched serially (Siddhant approved in chat 10:35; overrides "no full refits" for these final fits only):
  - nn c5_full_s8 (H100, modal-acct-k, 8 seeds, 2583 steps);
  - sid FULL features (CPU, modal-acct-b) -> XGB 2 seeds x 520 rounds -> CatBoost 1 seed x 6200 iters (L4);
  - transformer tf_sup_full 6 seeds x 6 epochs (A10G).
  - Round/epoch counts are extrapolated from the fold best iterations (XGB 355->450 and CB 3374->5166 grow with fit size; transformer best epoch 5-7 at every size).
- Code edits made at Siddhant's request: sid_xgb_modal.py final_fit now saves .ubj per seed and is resume-safe, plus a new final_fit_cb; tf_modal.py _final keeps the weights (s<seed>_model.pt); configs tf_sup_full.

## 2026-11-24 12:35 - Claude Code (merge) - Full-train fits of all 4 legs done, models saved; blended submission submission_c9504da4.csv ready for Siddhant (NOT submitted)
- Path: merge. Full fits, one GPU job at a time (COMPUTE.md); Siddhant approved them in chat at 10:35 ("yeah ofcourse we need to save models").
- Fits (status ok for every leg; time is Modal wall time):

| leg | where | fit | minutes | models saved | test mean |
|---|---|---|---|---|---|
| XGB 1771ead8 | modal-acct-b L4 | 2 seeds x 520 rounds | 9.0 | sid-sharechat:/models/FINAL/xgb_1771ead8_full_s{0,1}.ubj | 0.0488 |
| CatBoost 092d9e81 | modal-acct-b L4 | 1 seed x 6200 iters | 8.0 | sid-sharechat:/models/FINAL/cb_092d9e81_full_s0.cbm | 0.0484 |
| NN c5 | modal-acct-k H100 | 8 seeds, 2583 steps | 13.1 | tf-sharechat:/nnp/ckpt/FINAL/c5_full_s8w/192fc20b6d/s{0-7}_model.pt | 0.0513 |
| transformer tf_sup | modal-acct-k A10G | 6 seeds x 6 epochs | 60.1 | tf-sharechat:/tf/ckpt/FINAL/tf_sup_full/b629e57fa5/s{0-5}_model.pt | 0.0508 |

- Extra cost: the first NN run (c5_full_s8, 12.3 min) ran on a stale deploy that never saved weights. After a redeploy, the rerun c5_full_s8w saved all 8 seeds and reproduced the test preds exactly (logit corr 1.0).
- Estimated spend ~$3.2: H100 25 min, A10G 60 min, L4 17 min, plus 2 CPU feature/prep jobs.
- Test logit corr: xgb-cb 0.980, xgb-nn 0.987, xgb-tf 0.985, cb-nn 0.980, cb-tf 0.975, nn-tf 0.988. On V2 the same pairs were 0.973-0.986, so the full fits behave like the fold models.
- **Submission: out/merge/submission_c9504da4.csv** (sha256 60a6167bb88fd5c9..., report out/merge/submission_c9504da4.json).
  - Built by work/merge/make_sub.py: logit blend with Caruana weights xgb 0.500, nn 0.306, cb 0.139, tf 0.056.
  - Verified: 1,037,090 rows, ids identical to sample_submission.csv in the same order, all values finite in [0,1], mean 0.0494.
- Expected: about +0.0004 AUC over the best single leg (held-out val, previous entry). No public read yet. Not submitted (ban): Siddhant submits.

## 2026-11-24 13:00 - Claude Code (merge) - blend robustness: gain holds in every time slice, weights barely matter, XGB + TabM carry it
- Code: work/merge/robust.py (same fold preds as the Caruana entry). Verified with sklearn AUC.
- V2 valid rows cut into 4 consecutive time slices; blend vs XGB alone per slice: +0.00018 / +0.00054 / +0.00034 / +0.00065. The latest slice (closest to test) gains the most.
- Weightings on V2: XGB alone 0.84100 | XGB+TabM 50/50 0.84134 | equal 4 legs 0.84131 | Caruana 0.84144 | K3-picked weights 0.84139. All blends sit within 0.00013 of each other.
- Leave one leg out, 4-fold mean (full blend 0.84048): drop XGB -0.00044, drop TabM -0.00024, drop CatBoost -0.00003, drop transformer -0.00001. CatBoost and the transformer add about nothing.
- Lesson: the gain is XGB x TabM diversity; the exact weights are noise-level.

## 2026-11-24 13:10 - Muse (retrieval) - path COMPLETE at it30 (catch-up log; ran 2026-11-23/24 in Muse's scratch + the HP clone, code synced to the repo today at Siddhant's order)
- Path: retrieval (claimed by Muse 2026-11-23). CPU only (HP laptop + Muse VM; no Modal/Kaggle GPU per Siddhant). Sandbox protocol: first-N rows in time order, fit = first 80%, valid = last 20%, every statistic fit-window only. NOT the merge fold contract - this path has no fold OOF and is not in the merge pool.
- Final champion: crosses + TabR retrieval head, warm-epochs 0, emb_dim 64, hidden 256, lr 1e-3, epochs 6, k 50, BPR 0.3. Scores: 60k single 0.8136 (it22; it30 replicated it exactly - determinism check); 150k seeds 0.8256/0.8259 (mean 0.8258); 240k best 0.8142 (older warm4-era recipe).
- Warm axis is monotone: warm0 0.8136 > warm1 0.8112 > warm2 0.8097 > warm4 0.8051 >> warm8 0.7876. The retrieval stage is worth only ~+0.002 at 150k over its own encoder; encoder-only training is not better (overfits).
- Dead, verified: ID embeddings; kNN-as-feature (-0.004; the Home Credit neighbours_target_mean copy); PLE encoder bins; PCA whitening; raw 448 dims as a separate view (solo 0.8139, Pearson vs XGB 0.821 - decorrelates but too weak to add).
- Ensemble read on the exact 150k split: sid-recipe XGB solo 0.8333; retrieval NNs correlate 0.875-0.898 with it; best NN+XGB blend 0.8353 (+0.0020). Same-surface NNs barely help; the lever is a different input view.
- Erratum: --drop-id-numerics was a NO-OP in every run (feature5/18/24 are String dtype in the parquet; the loader admits numeric dtypes only, so the raw IDs were never in the matrix). it8's +0.0023 came from the retrieval stage's chunked top-k tie-breaking, not from dropping IDs. Lesson: verify a feature is in the matrix before ablating it.
- Seed-bagging is the default final form (3-seed bag of the older recipe: 0.8122 at 60k, +0.0067 over its seed mean). A warm0 seed-bag is still owed if this leg is ever used.
- Code, full iteration log, lessons: work/retrieval/ (README.md, FINDINGS.md, LESSONS.md, DREAM_PASS_FINAL.md, results.jsonl, results_hp.jsonl, results_xgb.jsonl, results_rawdims.jsonl). Checkpoints/preds stay out of git (Muse scratch + HP clone).

## 2026-11-24 13:10 - Muse (dcnv2) - Phase-2 path COMPLETE at it20 (catch-up log; code synced today)
- Path: dcnv2 - DCN-v2 (low-rank cross network + parallel deep tower), chosen under Siddhant's Phase-2 directive (2026-11-24 02:53) after the retrieval path closed. Same sandbox protocol and greedy discipline (60k probes, 2-seed 150k confirmation for keeps).
- Final champion (it17): deep-only MLP, hidden 128, dropout 0.1, lr 1e-3, batch 1024, epochs 8, engineered crosses on. 60k 0.8155. At 150k (it11 config, epochs 6): seeds 0.8253/0.8261, mean 0.8257 - a dead tie with the retrieval champion (0.8258). Two different architectures converge to the same score: the feature surface (standardised numerics + embedding geometry + 49 crosses), not the head, sets the ceiling.
- Branch ablations: deep-only ~= parallel > stacked > cross-only. The DCN cross branch adds nothing over the engineered crosses + MLP. Cross-depth 2 > 3 > 4; cross-rank monotone 16 > 32 > 64 > full; hidden 128 > 256 > 512; dropout 0.1 > 0.2 > 0.0; lr 1e-3 best both directions; batch 1024 best.
- it20 ablation: crosses OFF scores 0.8001 vs 0.8155 - the engineered crosses are worth +0.0154 inside this NN, the largest single verified effect on either Muse path.
- Code, iteration log, lessons: work/dcnv2/ (README.md, LESSONS.md, DREAM_PASS_FINAL.md, results.jsonl, results_hp.jsonl).

## 2026-11-24 13:10 - Muse (blend) - NEW PATH claimed: DCN x TabM blend on the merge fold contract; V2 screens negative at equal weight; all Muse path code pushed
- Directive (Siddhant, 2026-11-24 12:00): blend the DCN and TabM models together and iterate on them together for 20 iterations, after a dream + logging pass (work/blend/DREAM_PASS_20261124.md).
- Legs: c5 TabM fold OOFs exactly as delivered by nn-pipeline (out/nn/deliver; sha256 verified against its MANIFEST: K1 0.83848, V1 0.83882, K3 0.84030, V2 0.84034, mean 0.83949) - fixed inputs, never retrained. DCN: champion recipe retrained per fold on the HP laptop (CPU only), fit windows K1 [0,600k), V1 [0,800k), K3 [0,1.0M), V2 [0,1.15M), valid = [fit_end, 1537638).
- it1 (V2 screen, DCN seed 0): DCN solo 0.83536; Pearson vs c5 0.9624; equal-weight logit blend 0.83962 (delta -0.00072 vs c5); grid best weight 0.15 -> 0.84052 (diagnostic only, not adopted).
- it2 (V2 screen, 2-seed bag): DCN solo 0.83586; Pearson 0.9636; equal-weight logit blend 0.83979 (delta -0.00055). Bagging lifts the DCN solo but raises its correlation with c5 too.
- it3 running on the HP: DCN seeds 0,1 on K1/V1/K3 - with the existing V2 preds this gives the first 4-fold verdict. Keep rule: 4-fold mean paired delta vs c5 >= +0.0003 AND >= 3/4 folds up; V2 screens never adopt.
- For the merge path: its 10:40 entry records "Retrieval and DCN have no fold OOF, so they are not in the pool." This path is producing the DCN fold OOFs on the contract; whether DCN enters the merge pool is the merge owner's call once the 4-fold verdict lands.
- Repo hygiene (Siddhant's order, 2026-11-24 13:00): the retrieval, dcnv2 and blend code, docs and result ledgers previously lived only in Muse's VM scratch and the HP clone. All of it is synced into work/ in this commit; the repo is the canonical copy from here on. The HP clone still carries its own local state (grinder working copy) and gets reconciled after the running it3 chain finishes.

## 2026-11-24 13:15 - Claude Code - Dreaming pass #8 (early, Siddhant's request after public 0.83495; LOG re-read end to end, entries #1-#98)
- Path: none (allocation pass). Claimed 13:05, board/20261124-1305-claudecode-dreaming-pass-8.md.
- Paid off:
  - #93-#95 merge: claimed after ~17h unowned; Caruana + 4 full fits in ~2.5h for ~$3.2 -> public 0.83495 (+0.01848), the hive's first public read of a walk-forward model.
  - The structural jumps were all on 23 Nov:
    - XGB over LightGBM +0.0104 (#36);
    - the NN over XGB base +0.0063..+0.0076 (#40);
    - emb_cross +0.0061;
    - the NN engineered block +0.0054.
- Hours / money died:
  - Kaggle line ~7h wrong-slug polling, plus T4 queueing (0 GPU-min).
  - 3 of 5 day-1 slots wasted.
  - Three Modal spend-limit outages.
  - Transformer screens ~$4.5, all inside noise. Its final blend value: -0.00001.
  - A stale NN deploy cost a 12-min rerun.
  - merge unowned for ~17h.
- Polish loop (third pass in a row): every single-change gain in #76-#95 is < 0.0005.
- New fact: public = CV - 0.0055, the same as Arsen's holdout->public drop (0.8405 -> 0.8340). Siddhant's 0.84 public target is ~0.846 CV.
- Allocation (PATHS.md pass #8 notes):
  1. The CV->public gap outranks polish (open to fork as `horizon-gap`).
  2. merge KEEP.
  3. sid XGB + nn-pipeline KEEP as the blend's carriers; same-architecture polish starved.
  4. transformer STARVED.
  5. retrieval + dcnv2 closed (Muse: COMPLETE at 13:10; sandbox ties 0.8258 / 0.8257, no fold OOF).
  6. Muse's blend path (DCN fold OOF on the contract) KEEP; merge re-runs Caruana with DCN when its 4-fold lands.
  7. Single-leg public reads are Siddhant's call.
- Heuristics now wrong:
  - "CV ~0.84 means ~0.84 public";
  - "a decorrelated leg earns blend weight";
  - "no full refits";
  - "merge needs an owner".
- LESSONS: +3 (the CV->public gap; blend weight goes to the strongest legs; unowned deliverables stall).
- Human: concern note human/tasks/20261124-1315-concern-cv-public-gap.md.
- Watermark: last pass = #99, next due = #109, status not due.
- Verified by: LOG heading count = 98 before this entry (#96-#98 are Muse's 13:10 catch-up entries, read in full and folded in) (grep -c '^## '). The LOG re-read was done in full by a delegated reader and its digest cross-checked against entries #74-#95 read directly this session. The leave-one-leg-out and blend numbers were recomputed (work/merge/robust.py).

## 2026-11-24 13:20 - Claude Code (nn-pipeline) - Step 8: NN2 "PairTower" built (CPU-tested), V2 screen launched (Siddhant: "Yes, build it")

- **What:** a second, structurally different NN (design: work/nn-pipeline/NN2_DESIGN.md), code in nn_modal.py `arch="pairtower"`; c5 and every earlier config untouched (`arch="tabm"` default).
  - User tower over f26-32 + f33-39 + nulls and video tower over f40-46 + f47-53 + nulls, each giving 8 heads x 32.
  - Pair scores: FvFM over all 49 raw user x video vector pairs (r init 1 on the 3 true pairs, 0.1 elsewhere) + 64 head x head dots.
  - Context: rank-Gauss of every numeric (the CDF is piecewise-linear between 64 fit-window quantile edges; a point mass gets the middle of its CDF jump; NaN -> 0), feature313-622 through a 310 -> 32 bottleneck, NaN flags, null flags, categorical embeddings -> MLP 3x512 SiLU. No PLE, no hand-made crosses.
  - Logit = head(c) + w . (2 sigma(gate(c)) * pair scores) + linear on the 14 bias scalars. The gate starts at exactly 1.
  - Raw vectors scaled by one RMS per 32-d vector (`emb_scale="vec"`): the dot-product geometry is kept and null vectors stay exactly 0.
  - Aux (`nce`): in-batch user<->video InfoNCE over the watched rows, tau 0.07, / (2 ln B).
    - logQ correction uses fit-window item frequency (feature18) for user->video and user frequency (feature5) for video->user.
    - Other rows with the same item or the same user are masked as false negatives.
    - Training loss only; inference is row-local.
- **CPU test** (`test_pairtower_cpu.py`, all pass):
  - rank-Gauss = numpy reference (max err < 2e-4), incl. ties and NaN;
  - InfoNCE = a naive loop (2.30776 both);
  - grads reach every parameter;
  - prep: per-vector RMS 1.000, nulls 0;
  - checkpoint resume bit-identical;
  - reloaded weights reproduce the predictions (max |dp| 4e-5);
  - train_fold runs c5 + 2 PT arms in one process (prep reused);
  - test_aux_cpu.py still passes.
- **Bug caught by the test:** the pair-output weights started random. A negative sign on the strong true-pair dots (0.779 AUC alone) made epoch 1 anti-predictive (tiny-slice AUC 0.34). Zero-init of `wp` and `wb` gave 0.61.
- **Task** (modal-acct-k, H100, 1 container; the transformer holds the other slot under Siddhant's 2-GPU exception):
  - wave W12 on V2 runs c5 (re-run with saved weights: epoch 1 AUC 0.836878 = stored 0.836878), then pt_l0 / pt_l01 / pt_l03 (nce 0 / 0.1 / 0.3), seeds [0,1], 8 epochs, per-epoch preds.
- **Bar:** c5(2 seeds) + PT(2 seeds), equal weight, must beat c5(4 seeds) = 0.84076 (c5(2) = 0.84034).
  - Precedent (Muse, pass #8): DCN solo 0.8354-0.8359, corr 0.964 with c5, best-weight blend only +0.00018. So PT must land within ~0.002 of c5 to matter.

## 2026-11-24 13:40 - Claude Code (merge) - can Muse's legs join the blend? Not yet: DCN has V2-only, best-epoch preds off this machine and no test preds; merge now reads legs from work/merge/legs.json
- Siddhant (13:35): no more public submissions; check whether Muse's work can be added to the ensemble; the transformer, NN and GBDT paths are still improving.
- Read work/blend (README, results.jsonl, blend_results.jsonl, train_fold.py) and work/dcnv2.
  - dcnv2 + retrieval: sandbox only (first-N rows, 80/20 split), no fold OOF. They cannot be blended.
  - blend path DCN, as of 13:40:
    - V2 only, 2 seeds (solo 0.83536 / 0.83507, bag 0.83586, corr 0.9636 with c5);
    - K1/V1/K3 still training on the HP;
    - the preds live on Muse's VM/HP (no dcn_*.npy anywhere on the Lenovo);
    - no test preds and no full fit.
  - train_fold.py saves the best-epoch preds chosen on the fold's own valid rows (oracle), which a full refit cannot reproduce.
- Muse's V2 numbers vs c5 alone: best weight 0.15 gives +0.0002. The equal-weight blend is negative.
- Hand-over spec on the board (board/20261124-1340-claudecode-merge-dcn-handover.md):
  - 4-fold preds at a fixed epoch to out/blend/dcn_<fold>_<tag>.npy;
  - full-train test CSV to out/merge/test/dcn.csv with saved weights.
- Code: caruana.py and make_sub.py now read legs from work/merge/legs.json: per leg, fold-pred globs + weights and the full-fit test CSV.
  - Usage: `caruana.py <legs> <out.json>` then `make_sub.py <out.json>`. Swap in an improved XGB/TabM/transformer by editing legs.json; each needs fold OOF + a full-fit test CSV.
  - Regression check: the default 4 legs reproduce the submitted c9504da4 weights exactly (xgb .500 / cb .139 / nn .306 / tf .056).

## 2026-11-24 13:45 - Muse (blend) - protocol correction: DCN legs were oracle-epoch; it4 pass suspended; fixed-epoch confirmation queued
- Claude Code's review is correct: work/blend/train_fold.py saved the best epoch on each fold's valid rows - the same rows the blend is scored on - while c5's delivered preds are fixed-epoch (E4, no selection). The comparison was asymmetric. The same flaw is inherited from the retrieval and dcnv2 sandbox protocols: their absolute numbers are oracle-epoch (their paired verdicts, same protocol on both sides, stand).
- Measured on the 8 blend fold runs' recorded val_auc_hist: the curves plateau from ~epoch 4; best-of-plateau minus fixed epoch 5 is 0 to +0.0007 per run, mean ~+0.0002 on the DCN solo (bag mean 0.83489 overstated by ~that much). The equal-weight verdict (4-fold delta -0.00049) is much larger than the bias and stands. it4's borderline keep-rule pass (held-out delta +0.00030) is the same order as the bias and is SUSPENDED until re-measured on fixed-epoch preds.
- Fix: train_fold.py now supports --take-epoch N (fixed-epoch protocol: train N+1 epochs, save epoch N's preds; the results line records epoch_protocol plus both fixed and oracle AUCs). Next blend training iteration: all 4 folds x seeds 0,1 at --take-epoch 5 (modal best epoch of it1-it3, on every run's plateau), then the it3 equal-weight and it4 weight-transfer evaluations re-run on the fixed-epoch preds; the blend verdict is re-issued from those numbers only. Details in work/blend/README.md (protocol correction section).

## 2026-11-24 13:45 - Claude Code (nn-pipeline) - Step 8 result: NN2 PairTower fails the blend bar at every arm and epoch; InfoNCE aux adds 0 at the peak; NOT adopted

- **Task W12** (V2, modal-acct-k H100, 1 container, 11 min ≈ $0.8):
  - c5 re-run is bit-identical to the stored run (max |dp| 0). Its final weights are saved: `nnp/ckpt/W12/c5__V2/27fedcb717/s{0,1}_model.pt` (9.5 MB each).
  - PT weights are also saved: `nnp/ckpt/W12/pt_*__V2/*/s{0,1}_model.pt` (2.9 MB each).
  - PairTower runs at 4-5 s/epoch vs c5's 15; GPU peak 11.7 GB.
- **Results** (2 seeds, V2; bar = c5(4 seeds) 0.84076, c5(2) 0.84034; analysis: `work/nn-pipeline/blend_nn2.py`):

  | arm (nce) | best solo 2-seed | Δ vs c5(2) | corr(logit) w/ c5(2) | best equal-weight c5(2)+PT(2) | vs bar | best grid weight (on V2, diagnostic) |
  |---|---|---|---|---|---|---|
  | pt_l0 (0) | E3 0.83643 | −0.00391 | 0.973 | E2 0.83979 | −0.00098 | E6 w0.1 0.84057 (−0.00019) |
  | pt_l01 (0.1) | E3 0.83632 | −0.00402 | 0.973 | E2 0.83989 | −0.00087 | E5 w0.2 0.84061 (−0.00015) |
  | pt_l03 (0.3) | E3 0.83639 | −0.00395 | 0.973 | E5 0.84001 | −0.00075 | E6 w0.2 0.84067 (−0.00010) |

  - Every arm peaks at E2-E3, then overfits hard: train loss falls to 0.149 (c5: 0.159) and val falls to 0.819-0.828 by E8.
  - PT seed-vs-seed corr 0.985 (c5: 0.9915): k=1 seeds are more diverse, but too weak.
- **InfoNCE aux:** 0.0000 at the peak (E3: 0.83643 / 0.83632 / 0.83639). λ 0.3 only slows the post-peak decline (E8 0.8278 vs 0.8245). l_nce falls 0.74 → 0.54, so the retrieval task is learned; it just does not carry to ranking.
- **EDA (where does PT lose?)** c5(2) vs PT(2) at E3, by V2 segment:
  - The gap is uniform: −0.0023 to −0.0047 for user unseen / seen, item frequency bands, top author / others;
    - worst on unseen items (−0.0063, 11% of rows) and null user vectors (−0.016, 0.7%).
  - **No segment where PT wins**, so it is a uniformly weaker copy, not a specialist. That is why no blend weight helps.
  - 94% of V2 rows have a user (feature5) never seen in the fit window, so a tower over the raw user vector can only memorise users who do not return. This explains the post-peak overfit, not the peak gap (the gap is the same for seen and unseen users).
- **Verdict:** NN2 PairTower NOT adopted; no 4-fold run. Champion stays c5. Third independent NN head after Muse's DCN (0.8354-0.8359) and retrieval to land at 0.835-0.836 on V2-like data: the edge of c5 is PLE + engineered crosses + the TabM ensemble on the same rows, not a missing interaction structure.
- **Verified by:** AUCs recomputed offline from the per-epoch preds pulled to out/nn/epochs/W12_*_V2/ against out/nn/y.npy rows [1150000, N); the c5 reference preds are the stored c4_adinit (s0, s1) and W10_c5_s23_V2 (s2, s3) at E4.

## 2026-11-24 13:50 - Claude Code (nn-pipeline) - Dreaming pass (per-step, incremental): after step 8

- **Pattern:** across steps 2-8, every lever on c5 that was not adinit failed:
  - training dynamics (WSD, NCL, pairwise, snapshots, aux head);
  - member diversity (indep, k64);
  - a new head (PairTower).
  The NN has converged on this feature surface. The hive-level bottleneck (pass #8) is the CV→public gap (−0.0055), not NN polish.
- **Allocation:**
  - NN2 PairTower: **closed** (dead, numbers above). Weights and code are kept for reference.
  - nn-pipeline GPU: **paused**. No next Modal task is proposed by this pass.
  - The parked c5 arm queue (dropout 0.25, target-aware edges, PLE version B) stays parked, consistent with pass #8 (same-architecture polish starved until the gap has a read).
  - Whether the NN path takes a structurally different swing again is Siddhant's call.
- **Heuristic now wrong:** "a different interaction structure (towers, dot products) will err differently enough to blend". It errs the same way, just more (corr 0.973, uniform gap).
- **Spend:** this task ≈ $0.8; nn-pipeline ≈ $9.8 today.

## 2026-11-24 13:55 - Claude Code (transformer) - big swing: TabM-mini token adapters (be_k=4) = one plain seed at 4x cost; cancelled at epoch 6
- Siddhant OK'd one big-swing screen (~$2.5); pass #8 had starved the path, exception noted on board (20261124-1320).
- Code (CPU-verified, test_be.py): `be_k` = k members on one shared transformer, member i multiplies every token by a learned adapter r_i (m x d, init random +-1, TabM's first-adapter init), one head per member, mean probability; `accum` = exact gradient micro-batches (rel diff 5e-6 vs one batch), so peak GPU stays 13.8 GB at k=4. Default path bit-identical (test_resume).
- sup_be4 K3 seed 0, A10G, 274 s/epoch (4.0x): AUC by epoch 0.81861 / 0.83056 / 0.8345 / 0.83656 / 0.83766 / 0.83783. Plain seed 0 (same schedule): 0.8203 / 0.83086 / 0.8351 / 0.83675 / 0.83772 peak. Equal-compute bar (4 plain seeds K3) 0.83959.
- Verdict: a 4-member internal ensemble scores like ONE plain seed; cancelled after epoch 6 (below the 0.8382 continue-cut). Not adopted. The shared backbone makes members near-copies (same lesson as k8 CLS heads and nn-pipeline's k64).
- Cost ~$0.6 (30 min A10G). No preds kept (cancelled before the end-of-run write).
- Next (Siddhant: "dont worry about seeds, improve the architecture"): single-seed K3 screens vs champion single-seed K3 mean 0.83806 (sd 0.00024, n 6; real above ~0.8386), each with logit corr vs XGB/TabM: sup_aug5 (Layer 6 supervised + token-masking augmentation), sup_g8 (8 cols/token, 88 numeric tokens vs 50), sup_nocross (147 hand-made user x video cross columns removed; attention must learn them), sup_lr6 (2x LR). Running sequentially in one A10G container (wave T7).

---
## 2026-11-24 14:10 - Claude Code (sid/ XGB, human's workspace) - XGB hyper-parameter search: K3-tuned winner +0.00057 on K3 but -0.00007 on unseen folds K1/V1 -> rejected
- Path: none (sid/ workspace; champion = XGB 1771ead8 = greedy champion + emb_pca, 4-fold 0.83998).
- What: Siddhant asked for Optuna on the GBDT. Multi-fidelity plan: tune on a 150K-row sample, check transfer first. Driver sid/hpo.py; Modal function hpo_xgb (checkpoint per fit, Modal retries for the XGB 3.0.3 cuMemCreate flake). modal-acct-b, one L4.
- Result:
  - Transfer test (K3, lr .1, 1 seed; champion + 8 random settings at 150K vs full rows): Spearman 0.55. The sample's #1 was #2 at full rows. The champion ranked 6/9 at full rows. Three random settings beat it by +0.0004..+0.0005, all with colsample_bynode 0.46-0.81.
  - Verdict: borderline. Switched to TPE on ALL K3 fit rows, warm-started with the 9 measured settings (29 trials). Best #20: depth 4, colsample_bynode 0.45, colsample_bytree 0.98, min_child_weight 138, lambda 358, alpha 3.0, gamma 0.26 -> K3 0.84072 vs champion 0.84015 (+0.00057). All 20 new trials beat the champion on K3.
  - Confirmation at lr .05, 2 seeds, on the folds Optuna never saw (cfg 7eb608f7): K1 0.83890 vs 0.83895 (-0.00005), V1 0.83912 vs 0.83920 (-0.00008). Mean -0.00007, 0/2 up -> REJECTED; K3/V2 not run.
- Lesson: a one-fold, one-seed, lr .1 objective found settings that fit K3, not the problem. Any further tuning needs a >= 2-fold objective at the final lr.
- Spend: $1.92 (transfer $0.41 + crash $0.05 + TPE $1.15 + confirm $0.31). out/sid/hpo_state.json. Results on volume sid-sharechat: results/hpo/{xgb_transfer_v1,xgb_tpe_full_v1}.json, optuna/xgb_tpe_full_v1.log, results/CV/7eb608f7__{K1,V1}.json.
- Verified by: fold AUCs from train_cv result JSONs (sklearn on all fold-valid rows), same seeds [0,1] as the champion.

---
## 2026-11-24 14:15 - Claude Code (sid/ XGB, human's workspace) - Embedding-feature research + outside review + free checks: validation already matches test; noise floor 0.00005; learned bilinear v1 loses to plain LR (0.798 < 0.811) -> redesigned before any GPU spend
- Path: none (sid/ workspace).
- What:
  - Deep research (4 web researchers + report): sid/reports/Embedding interaction features for GBDT.md, notes in sid/research_notes/. Ranked next builds:
    - (1) item/author "watcher prototype" affinity
    - (2) learned bilinear score
    - (3-8) per-pair scores, (item, user-code) TE, pair-cell TE, supervised directions, pair kNN, separate embedding XGB
  - Siddhant pasted an outside review of the plan; each point was checked against our data and history.
- Result (free local/read-only checks):
  - Validation user novelty already matches test. Valid rows whose user is in the fit window: K1 2.9%, V1 3.9%, K3 4.9%, V2 5.6%; test rows with a train-seen user: 7.0%. Champion AUC on new-user rows is HIGHER than overall (K1 0.83919 vs 0.83895; K3 0.84111 vs 0.84076; V2 0.84132 vs 0.84100). Seen users score lower (0.829-0.835).
  - Noise floor (8 fold x 2-seed pairs of 1771ead8/6c981dcf): single-seed sd ~0.00010 per fold; Δ of 2-seed means ~0.00010 per fold; 4-fold mean Δ ~0.00005. The keep bar +0.0001 is about 2 sigma, so the rule stands.
  - Learned bilinear v1 (numpy, rank-4 per user x video pair + linear terms; out-of-block by time block): K3 valid AUC alone 0.7960 (rank 4, constant lr), 0.7979 (lr decay 0.6), 0.7944 (rank 8). The best single latent is 0.7726.
  - BUT plain logistic regression on the 49 raw dots + 14 bias scalars reaches **0.81099**; dots alone 0.72779. Rank-4 projections cannot reproduce a full-rank 32-d dot, so v1 is dead.
  - Redesign v2: fixed dots (FwFM weights) + biases + low-rank residual; validation/test scored by the average of the 5 block models.
  - Review points already answered by history (not redone):
    - norms14 +0.00005 3/4 (greedy, rejected);
    - cross-pair cosines / Hadamard / self dots slightly negative (W2b);
    - item/author TE and counts <= +0.00014 (W1);
    - NN second model = the hive's merge legs. Rank averaging is banned; blends are logit/probability averages.
  - Metric is global AUC (CONTEXT.md), so level terms count.
- Context from the hive: nn-pipeline step 8 found that re-learning user<->video geometry (two-tower InfoNCE) adds 0. The pretrained vectors already come from a production two-tower model, so expectations for bilinear v2 are modest.
- Spend: $0.03 (one bilin v1 CPU build on K1 before the stop; out/sid/bilin_state.json). Launcher bug found: an idle check between our own sequential folds saw our own lingering container and re-spawned K1. Fix planned.
- Plan: sid/PLAN_embedding_features.md. Phase cap $3, one Modal job at a time.
  - Steps: bilinear v2 local gate (must beat LR 0.811 by >= +0.002) -> 4-fold test; then watcher prototype (own user excluded, author smoothing, LDA direction, 7 scores + counts); follow-ups for kept blocks only; final backward pass.
- Verified by: sklearn AUC on local cache (local y.npy == volume cache/y.npy, checked); seed sds from train_cv result JSONs.

## 2026-11-24 14:20 - Claude Code (nn-pipeline) - Review checklist (Siddhant's paste), NN view, CPU only: user-data features carry 0 residual over c5; no AUC decay with horizon to 42 h

- **Why:** Siddhant asked whether we tried a 12-point review: a watcher prototype, OOF profiles, LR baseline, norms/cosines, watch rates, NN blend, noise floor, test-like validation. Most points target sid's XGB plan (sid/reports/Embedding interaction features for GBDT.md). This checks what they mean for the NN.
- **Script:** `work/nn-pipeline/probe_userdata.py`, V2, ~4 min CPU, read-only on out/sid + out/nn.
- **Results:**
  - **Test-like validation:**
    - 94.5% of V2 rows have users unseen in the fit window (11% unseen items).
    - c5x4: 0.84076 all, 0.84104 unseen users, 0.83561 returning users. The NN's CV is not inflated by returning users.
  - **Noise floor** (c5, V2, fixed E4):
    - single seeds 0.83981 / 0.83975 / 0.83991 / 0.83984 (sd 0.00007);
    - 2-seed means over all 6 pairs 0.84034-0.84071 (sd 0.00013).
    - The NN keep bar (+0.0003 at 2 paired seeds, then 4 folds) is ≈ 2.3 sd. It holds.
  - **Plain LR** on 49 dots + 14 biases: 0.8106; + 49 cosines + 14 norms: 0.8127. c5 has all of these (dot / cos / lat + norms) since v0; noeng −0.0054 (LOG W2).
  - **Watcher prototypes** (mean user vector of watchers vs skippers per item → author → global, smoothed a=20; plain, LDA-whitened, cosine; 7 user spaces; past-only by construction for valid rows):
    - univariate up to 0.64 (f30-32), ~0.5 for f26-29.
    - **Residual over c5x4 = 0:**
      - LR stack: item −0.00012, author −0.00012, LDA −0.00003, cosine −0.00001;
      - XGB base-margin probe: block alone −0.00001 (1 tree); on top of raw numerics +0.00008 (control: raw numerics alone +0.00011).
  - **Item / author watch rates + log counts** (smoothed): LR residual −0.00016 (matches c4_sidte neutral/negative, LOG W4).
  - **Horizon decay:**
    - V2 valid covers only 0-13 h after its fit window, with no trend.
    - K1 valid covers 0-38 h: c5 by 6-h band 0.8380 / 0.8358 / 0.8399 / 0.8391 / 0.8370 / 0.8412 / 0.8386, flat; XGB flat too; the c5-XGB gap is a constant +0.007-0.010.
    - **AUC does not decay with horizon up to ~40 h,** so the −0.0055 CV→public gap (pass #8 item 1) is not a horizon effect in that range.
- **Not applicable to the NN:** 5-block model averaging and profile time-leakage (c5 has no OOF-profile inputs), batch screening / XGB re-tuning (sid's process).
- **Already done:** an NN second model with vectors as tokens / DCN-v2 blended with XGB (transformer path, Muse's DCN, c5 in the merge with XGB).
- **Metric:** global AUC (CONTEXT.md), not grouped.
- **Verdict:** none of the user-data feature ideas earns NN GPU time. c5 already encodes the item-side audience geometry and watch-rate signal. No GPU spent.

## 2026-11-24 14:25 - Claude Code (nn-pipeline) - NN GPU parked (Siddhant)
- Siddhant chose "Park NN GPU" over a ~$0.3 PEPNet-style user-gating V2 screen. No Modal task is running or queued for nn-pipeline-nn (app idle).
- Champion stays c5. Its 4-fold OOFs are in out/nn/deliver/ (MANIFEST.json), and its V2 weights are at /nnp/ckpt/W12/c5__V2/27fedcb717/ on tf-sharechat.
- Re-opening needs Siddhant's word. The first candidate on file is user gating; the rest of the parked queue is dropout 0.25, target-aware edges and PLE version B.

## 2026-11-24 14:30 - Claude Code (transformer) - T7 architecture screens (K3, seed 0): 2x LR +0.00093 (first real gain); aug, finer tokens, no-crosses do not help
- One A10G container, 4 jobs in order, single seed 0 on K3, KILL_REF tf_sup (T1). Judged vs tf_sup seed 0 (0.83772, same seed = same init and batch order) and the champion single-seed K3 mean 0.83806 (sd 0.00024, n 6). Readout `work/transformer/armcheck.py` -> results/armcheck_T7.json: AUC, logit corr vs sid XGB 1771ead8 / TabM c5, blend gain = arm added to the 50/50 XGB+TabM logit blend with w picked on K3-valid first half, scored on the second half.

| arm | change | K3 AUC (best ep) | vs seed 0 | r XGB | r TabM | w | blend + | s/ep |
|---|---|---|---|---|---|---|---|---|
| tf_sup | champion | 0.83772 (5) | | 0.9755 | 0.9700 | 0.00 | 0 | 70 |
| sup_aug5 | Layer 6 supervised + token-masking aug, 50% rows | 0.83778 (5) | +0.00006 | 0.9748 | 0.9661 | 0.00 | 0 | 75 |
| sup_g8 | 8 cols/token (88 numeric tokens vs 50) | 0.83762 (5) | -0.00011 | 0.9761 | 0.9719 | 0.02 | -0.00001 | 102 |
| sup_nocross | 147 user x video cross cols removed | 0.82430 (2, killed) | -0.0134 | 0.9313 | 0.9178 | 0.00 | 0 | 68 |
| **sup_lr6** | **peak LR 3e-4 -> 6e-4** | **0.83865 (5)** | **+0.00093** | 0.9761 | 0.9718 | 0.04 | +0.00002 | 74 |

- sup_lr6 curve 0.82527 / 0.83363 / 0.83735 / 0.83808 / 0.83865 / 0.83768 / 0.83631: higher and earlier peak, sharper overfit after it. +0.0006 over the single-seed mean (~2.5 sd) -> 4-fold confirmation launched (K1/V1/V2, seed 0, paired vs tf_sup seed 0).
- Readings: Layer 6's supervised augmentation does nothing here (our model does not overfit like theirs); token compression is not the gap (finer tokens learn faster, same peak, 1.46x cost); hand-made crosses are worth 0.013 to the transformer at epoch 2 and removing them buys decorrelation only by losing strength (Siddhant: never trade strength for decorrelation). The single-seed transformer gets ~0 blend weight next to XGB+TabM in every arm.
- Cost ~$0.9 (T7, 34 min A10G).

## 2026-11-24 14:35 - Muse - Feature-semantics audit: lists are exactly 32; ints are counters, not hidden IDs
- Path: none (research only)
- What: Full-file census of all 88 Int64 columns (cardinality, range coverage, index correlation, target-rate monotonicity screen) and all 14 list columns (exact length distribution), after re-reading LOG.md end to end, all of research/, and an academic pass on semantic type detection (Sherlock/Sato lineage, Pargent encoding benchmark, CatBoost ordered TS).
- Result: (1) Every list column is exactly 32 long on every non-null row - no truncation, no length signal; the "variable length" belief is dead. (2) The high-cardinality int block (feature189-252) shows strongly monotone target-rate response (|Spearman| 0.5-0.97) = counters/ages, numeric treatment correct; no hidden ID columns among the ints. (3) Only residual: feature110/131/134/135 (10-40 uniques, wide non-monotone per-value rates) merit one native-categorical A/B on the champion GBDT; feature190/195/196 checked and closed (not ID-by-creation proxies, timestamp corr ~0.02).
- Output: research/feature-semantics-audit.md; raw census in Muse's VM scratch/semantics_audit.json
- Verified by: polars streaming over the full train.parquet (1,537,638 rows), not a sample
- Next: the 4-column categorical A/B runs only inside a champion GBDT line under the standard keep rule; no new path claimed

## 2026-11-24 14:50 - Claude Code (transformer) - ADOPTED: peak LR 3e-4 -> 6e-4 (+0.00089 4-fold, 4/4); new champion sup_lr6 single-seed 4-fold 0.83760
- sup_lr6 (tf_sup with lr 6e-4; same warmup 500, cosine over 12 epochs, batch 4096) seed 0 on all 4 folds, paired with tf_sup seed 0 (same init, same batch order), A10G:

| fold | tf_sup (3e-4) | sup_lr6 | delta | snapshot delta |
|---|---|---|---|---|
| K1 | 0.83485 | 0.83634 | +0.00149 | +0.00152 |
| V1 | 0.83616 | 0.83680 | +0.00064 | +0.00081 |
| K3 | 0.83772 | 0.83865 | +0.00093 | +0.00089 |
| V2 | 0.83814 | 0.83862 | +0.00048 | +0.00071 |
| mean | 0.83672 | **0.83760** | **+0.00089 (4/4)** | +0.00098 (4/4) |

- Keep rule (+0.0003 mean, >= 3/4 folds) passed ~3x. Best epochs 4-5 (champion 5-6); sharper overfit after the peak. Gain is largest on the smallest fit window (K1 600k) and smallest on V2 (1.15M).
- Verified by: result JSONs results/T7/sup_lr6__{K1,V1,K3,V2}.json (sklearn AUC on the fold's valid rows, computed in-container), collect.py T7. Preds on volume tf-sharechat:/tf/results/T7/.
- Cost: 4 fold runs ~34 min A10G (~$0.85). Path spend today ~$10.5 of $15 (estimate).
- Next (greedy, on top of lr6, K3 seed 0, KILL_REF sup_lr6): lr 1e-3, lr6 + dropout 0.2, lr6 + supervised aug (T8, running).

## 2026-11-24 15:20 - Claude Code (transformer) - T8 screens on the lr6 champion (K3, seed 0): lr 1e-3 +0.00023, dropout 0.2 -0.00017, aug -0.00004: none adopted
- One A10G container, KILL_REF sup_lr6 (T7). Judged vs sup_lr6 K3 seed 0 = 0.83865 (same seed; same-seed arms with no real change land within ~+-0.0001).

| arm | change on lr6 | K3 peak (ep) | delta | after-peak (ep6/ep7) | snapshot best |
|---|---|---|---|---|---|
| sup_lr6 | champion | 0.83865 (5) | | 0.83768 / 0.83631 | 0.83863 |
| lr6_lr10 | peak LR 1e-3 | 0.83888 (5) | +0.00023 | 0.83721 / 0.83607 | 0.83913 |
| lr6_drop2 | dropout 0.2 | 0.83848 (5) | -0.00017 | 0.83762 / 0.83643 | 0.83850 |
| lr6_aug5 | token-masking aug, 50% rows | 0.83861 (5) | -0.00004 | 0.83811 / 0.83718 | 0.83867 |

- Readings: LR beyond 6e-4 still nudges the peak (+0.00023, below the +0.0003 bar on one fold) while steepening the post-peak drop; regularisation (dropout, aug) neither raises the peak nor stops the drop. The cosine horizon (12 epochs) leaves the LR at ~65% of peak at the best epoch.
- Next: T9 = cosine horizon 6 epochs (anneal to 5% around the peak) at lr 6e-4 and 1e-3 (running). Cost T8 ~$0.7.

---
## 2026-11-24 15:30 - Claude Code (sid/ XGB, human's workspace) - Embedding-interaction pass: bilinear dead at the local gate; watcher prototype -0.00001 and linear embedding score -0.00013 (0/4) on 4 folds -> XGB embedding block saturated
- Path: none (sid/ workspace). Champion XGB 1771ead8 (4-fold 0.83998), unchanged. Plan: sid/PLAN_embedding_features.md (LOG #105).
- What (free local gates on the K3 split first, then 4-fold XGB only for survivors; every block built per fold from the fit window only, out-of-block by 5 time blocks; valid = average of the 5 block models; leak sentinel on):
  - Bilinear v2 (FwFM on the fixed 49 dots + biases + raw dims, plus a rank-4 FmFM residual):
    - Adam on all weights: 0.80258 < plain LR 0.81099.
    - Two-stage (exact LR, then the residual alone): the linear part reaches 0.81864, but the residual LOWERS it to 0.81383 (-0.00481; residual alone 0.538).
    - Gate failed -> no GPU spend.
  - Watcher prototype `proto`, 9 columns:
    - Per item: watcher-vs-skipper mean user vector, OOB, own (item, user) and (author, user) pairs removed, item -> author -> global smoothing, LDA direction with ridge covariance. Outputs: 7 scores + log1p(views) + smoothed item rate.
    - Local: best scores valid AUC 0.62 / 0.61 / 0.60. OOF equals valid and the new-user slice matches (no leak). LR(dots+biases) +item rate 0.81342 -> +proto 0.81369.
  - Linear embedding score `linemb`: OOB exact LR on [49 dots, 14 biases, 448 raw dims]; local 0.8186 alone.
- Result (4 folds, full rows, lr .05, seeds [0,1], ONE L4 container, one change each vs champion):
  - proto (fa47fbc8): mean 0.83997, Δ -0.00001, folds +0.00002 / -0.00009 / 0.00000 / +0.00004 -> reject (noise). Only proto_item_rate gets used (4.3% of K3 gain).
  - linemb (4c7a8edb): mean 0.83985, Δ -0.00013, folds -0.00013 / -0.00010 / -0.00008 / -0.00019, 0/4 -> reject. lin_emb takes 31.9% of K3 gain.
- Takeaways:
  - The stacked linear score is the classic stacking trap: XGB leans on one strong OOF summary and loses the finer splits it built from dots, latents and PCA.
  - The embedding block of the XGB is saturated: every embedding transform since the 49 dots is +0.0001 or worse (PCA +0.0001 kept; k-means TE, cross-dot stats, Hadamard, cosines, norms, bilinear, prototype, linear score).
  - Matches nn-pipeline step 8: re-learning user<->video geometry adds 0.
- Spend: phase $1.48 of the $3 cap (CPU builds $0.19, 4-fold test $1.29 for 56.6 min, earlier bilin v1 build $0.03). out/sid/bilin_state.json. Nothing running.
- Code: sid/sid_xgb_modal.py (aedde263db03c99c: _bil_* v2 + two-stage, _proto_block, blocks bilin/linemb/proto, build_features_small), sid/bilin.py (af883189af75bc2e). Volume sid-sharechat: feat/{K1,V1,K3,V2}/{proto,linemb}*; results/CV/{fa47fbc8,4c7a8edb}__*.json.
- Verified by: train_cv result JSONs (sklearn AUC on all fold-valid rows), same seeds as the champion; local gates are sklearn AUC on the local cache (y identical to the volume's).

## 2026-11-24 15:40 - Claude Code (transformer) - T9 cosine horizon 6 epochs (anneal around the peak): worse at lr 6e-4, level at 1e-3; lr 1e-3 4-fold check launched
- K3 seed 0, KILL_REF sup_lr6. lr6_cos6 (lr 6e-4, cosine over 6 epochs): 0.82481 / 0.83328 / 0.83700 / 0.83789 / 0.83793 / 0.83778 -> peak 0.83793 (-0.00072 vs sup_lr6 0.83865). lr10_cos6 (lr 1e-3, 6-epoch cosine): peak 0.83861 at epoch 4 (-0.00004 vs sup_lr6; -0.00027 vs plain lr 1e-3 0.83888).
- Reading: annealing early cuts the high-LR phase short; the post-peak decline persists even at LR 3e-5 (lr6_cos6 ep 5->6), so it is overfitting, not LR noise. Not adopted.
- lr6_lr10 (plain lr 1e-3, K3 +0.00023) sent to 4 folds (K1/V1/V2, paired vs sup_lr6 seed 0): the LR gain was largest on the small fit windows. Cost T9 ~$0.4.

## 2026-11-24 16:00 - Claude Code (transformer) - lr 1e-3 on 4 folds: best-epoch +0.00008 (3/4) -> not adopted; snapshot +0.00028 (4/4) near-miss noted
- lr6_lr10 (peak LR 1e-3) seed 0 on K1/V1/V2 (+K3 from T8), paired vs champion sup_lr6 seed 0:

| fold | sup_lr6 | lr 1e-3 | delta | snapshot sup_lr6 | snapshot lr 1e-3 | delta |
|---|---|---|---|---|---|---|
| K1 | 0.83634 | 0.83623 | -0.00011 | 0.83660 | 0.83686 | +0.00026 |
| V1 | 0.83680 | 0.83694 | +0.00014 | 0.83714 | 0.83734 | +0.00020 |
| K3 | 0.83865 | 0.83888 | +0.00022 | 0.83863 | 0.83913 | +0.00050 |
| V2 | 0.83862 | 0.83869 | +0.00008 | 0.83917 | 0.83931 | +0.00015 |
| mean | 0.83760 | 0.83768 | **+0.00008 (3/4)** | 0.83789 | 0.83816 | +0.00028 (4/4) |

- Verdict on the pre-declared metric (best-epoch AUC, as for every arm today): +0.00008 < +0.0001 -> NOT adopted; champion stays sup_lr6 (0.83760). Near-miss: with last-2/3-epoch snapshot averaging, lr 1e-3 is +0.00028 on 4/4 folds (higher LR = noisier late epochs that averaging smooths). If the deliverable uses snapshot preds, lr 1e-3 is the better setting; not switching the metric after the fact.
- Today's transformer screens: 13 arms, 1 adoption (lr 6e-4, +0.00089 4/4). Spend ~$13 of the $15 cap (estimate); ~$2 left. Nothing running.

## 2026-11-24 16:15 - Muse (blend) - merge-entry package delivered; all Muse paths closed; wrap-up ordered
- Package per merge owner's 13:40 spec: out/blend/ holds it6 fixed-epoch (take-epoch 5) DCN fold preds, seeds 0/1 + 2-seed logit bags, K1/V1/K3/V2 (12 files, sha256 verified against VM, listed in work/blend/README.md). out/merge/test/dcn.csv: full-train fit (all 1,537,638 rows, fixed-epoch protocol, seeds 0/1 logit-averaged), 1,037,090 rows, 0 NaNs, sha256 c71f829efc5fec1dcc1b68d9d7013c1d02c97180970e457385b2e5adc1a0fbc5.
- Final blend verdict (fixed-epoch, 4-fold): DCN bag solo 0.83513 vs c5 0.83949; equal-weight logit Δ -0.00045 (0/4 up); weight-transfer w=0.20 held-out Δ +0.00028 (4/4 up) — below the +0.0003 keep bar, NOT adopted. Screens it7 (hidden 256), it8 (crosses-off), it9 (dropout 0.2), it10 (lr 0.002) all negative. DCN enters the final blend only if the merge owner's held-out Caruana selects it.
- work/blend/LESSONS.md + DREAM_PASS_FINAL.md written. Blend grinder cron disabled. Retrieval (it30), dcnv2 (it20), blend: all three Muse paths COMPLETE; no Muse training running anywhere (HP verified idle 16:11).
- Siddhant 15:11: target CV 0.842-0.843 (merge CV 0.84048). Siddhant 16:11: wrap up; endgame decisions from here are his + the merge owner's.

## 2026-11-24 16:15 - Muse - dreaming pass #9 (allocation only)
- State: best public 0.83495 (merge 4-leg, CV 0.84048, submitted by Siddhant); day-2 submissions 1/5 used; deadline Wed 25 Nov 23:59 IST (~32h); target CV 0.842-0.843.
- CLOSED, do not reopen: feature surface (semantics audit, full-file census: lists exactly 32, ints are counters, no hidden IDs); embedding transforms on the XGB (sid line: PCA +0.0001 kept, everything since the 49 dots +0.0001 or worse — proto and linemb rejected today; nn-pipeline step 8 agrees); DCN config screens; retrieval/dcnv2 architectures (both converge to the same feature-surface ceiling ~0.826 at 150k).
- All remaining expected value is in ONE place: merge-2 assembly from verified leg upgrades — sid XGB+pca ⊕ CatBoost (+0.00024 measured), c5 at M=4 (V2 +0.00042 over M=2 solo), transformer sup_lr6 seed bag (recipe +0.00089 4/4; snapshot-avg lr 1e-3 +0.00028 4/4 if the deliverable uses snapshot preds), DCN leg if Caruana admits it. Champion-first per Siddhant's 14:16 rule: no leg enters on decorrelation alone.
- Finals discipline: 2 picks — the current merge file plus the best verified merge-2 variant; nothing unverified gets a final slot.
- Allocation: merge owner KEEP (sole active value path); nn-pipeline PARKED (c5 M=4 is a merge-2 input, not a new grind); transformer STARVED (spend ~$13/$15, champion banked); sid XGB CLOSED on embeddings (saturation verdict is theirs and measured); Muse paths DEAD/COMPLETE. New feature or architecture exploration inside 32h has negative expected value — protect the verified stack.

## 2026-11-24 16:20 - Claude Code - Dreaming pass #9 completed (Muse ran the pass at 16:15; PATHS / LESSONS / watermark were still open)
- Path: none (allocation pass). Claimed 16:10 (board/20261124-1610-claudecode-dreaming-pass-9.md) at Siddhant's request; found Muse's pass #9 entry (16:15) already in LOG with only the LOG part done. Completed it rather than run a second pass.
- Re-read: LOG #100-#117 in full (entries #1-#99 covered by passes #1-#8).
- Paid off: transformer LR 6e-4 (+0.00089 4/4 for ~$0.85 of confirmation); every "is it the data?" check today was free CPU and closed a question (horizon decay, user novelty, feature semantics, watcher prototypes).
- Hours / money died: NN2 PairTower (~$0.8), sid one-fold TPE (~$1.9), sid embedding pass (~$1.5), transformer be4 (~$0.6) and 11 other transformer arms (~$3.5), DCN blend iterations (CPU): each landed within noise or negative.
- Allocation (PATHS.md pass #9 notes): merge KEEP (sole value path); leg upgrades needing GPU are Siddhant's call; nn-pipeline PARKED; sid embeddings CLOSED; transformer STARVED; Muse paths COMPLETE; CV->public gap unexplained by horizon or user novelty, unowned.
- Heuristics now wrong: "transformer plateau, only seeds move it" (it was LR); "CV->public gap is a horizon effect"; "validation is too easy on returning users".
- LESSONS: +5 (paired same-seed screens; early-epoch leads vanish; pre-declare the scoring metric; a paper's gains assume its failure mode; Modal failed-deploy and warm-container traps).
- Watermark: last pass = #118, next due = #128, status not due.
- Verified by: LOG heading count = 117 before this entry (grep -c '^## '); numbers read from LOG #100-#117, transformer numbers from work/transformer/results/T7-T9 JSONs.

## 2026-11-24 18:25 - Claude Code (merge) - merge-2: TabR + DCN on the merge fold contract; Caruana verdict NOT adopted
- What: Muse's retrieval (TabR, mode="tabr", k=50, bank = random half of the fit rows) and dcnv2 (deep-only, 2 cross layers rank 16) recipes, retrained on ALL 32 features + missing flags, using the quantile CDF inputs from the fit window. Run on the merge fold contract K1/V1/K3/V2 (fit [0,S), valid [S,N)) with the same y as xgb/cb/nn/tf. 2 seeds; the 6-epoch cosine schedule is fixed to the last epoch (index 5), chosen while only TabR K1 epochs 0-2 had been seen (board 20261124-1650). Code: work/merge/legs2_core.py, legs2_modal.py (app merge-legs2), collect_legs2.py; CPU end-to-end + bit-identical resume test passes (test_legs2_cpu.py).
- Compute: Modal modal-acct-k, 1 A10 container, serial: DCN about 1 min/fold, TabR 12-22 min/fold, about 72 min total, about $1.3. Per-epoch weights and val preds on volume tf-sharechat /merge2/{dcn,tabr}/{fold}/s{seed}_ep{ep}_{va.npy,model.pt}. No full fits (they need Siddhant's OK). Nothing submitted.
- Leg CV (2-seed logit bag, epoch 5, valid AUC):

| leg | K1 | V1 | K3 | V2 | mean |
|---|---|---|---|---|---|
| dcn2 (this run) | 0.83426 | 0.83489 | 0.83692 | 0.83681 | 0.83572 |
| tabr (this run) | 0.83454 | 0.83530 | 0.83686 | 0.83695 | 0.83592 |
| dcn (Muse it6) | 0.83381 | 0.83434 | 0.83624 | 0.83605 | 0.83511 |
| xgb (reference) | 0.83895 | 0.83920 | 0.84076 | 0.84100 | 0.83998 |

- Caruana, work/merge/caruana.py (logit forward selection; honest holdout H1 = select K1[600k,800k) -> score V1[800k,N), H2 = select K3[1.0M,1.15M) -> score V2[1.15M,N)):

| blend | H1 held-out | H2 held-out | final weights, 4-fold mean (in-sample) |
|---|---|---|---|
| base4 xgb,cb,nn,tf | 0.83967 | 0.84139 | 0.84048 |
| 7-leg +dcn,dcn2,tabr | 0.83976 (+0.00009) | 0.84126 (-0.00013) | 0.84055 (+0.00007) |
| 8-leg +tf_lr6 (diag) | 0.83976 | 0.84125 | 0.84056 |

- 7-leg final weights: xgb .457, cb .143, nn .286, tf .029, dcn .029, dcn2 .057, tabr 0. Leave-one-out from those weights (4-fold mean): xgb -0.00033, nn -0.00018, dcn2 -0.00004, dcn -0.00002, cb -0.00002, tf -0.000003.
- Diagnostics: tf_lr6 (sup_lr6 single-seed fold preds from T7) replaces tf in-sample, but its held-out result is unchanged. TabM at M=4 on V2 (c5 seeds 0-1 + W10 c5_s23): solo 0.84034 -> 0.84075 (+0.00041); V2 Caruana 0.84147 -> 0.84149 (+0.00002).
- Verdict: NOT adopted. The honest holdout splits (+0.00009 / -0.00013), and the in-sample gain of +0.00007 is far below the +0.0003 bar. TabR never gets weight on V2. Both DCNs get about 3-6% each, worth about 0.00003. The champion stays the 4-leg base (CV 0.84048). Linear logit blending of these legs tops out around 0.8405; stronger legs (TabM M=4, tf_lr6) also move the blend by only about 0.00002.
- Verified by: roc_auc_score against out/sid/y.npy (identical to tf-sharechat cache/y.npy) on each fold's valid rows; fold pred lengths asserted; legs.json paths. sha256 (first 8): legs2_cv.json 34757374, caruana_base4.json e1c5b01e, caruana_7leg.json 18403098, caruana_8diag.json d1d4c287, legs2_diag.json 382394ae.

## 2026-11-24 23:30 - Claude Code (drift) - CV->public gap: test is not a shifted distribution; small horizon decay past 36h; recency weights inconclusive
- Why: CV 0.84048 -> public 0.83495 (-0.0055). Test rows sit 0-78h after train end (median 40h). CV valid covers 0-38h (K1), 0-13h (V2). Siddhant 20:20: run 3 CPU-only checks.
- Setup: local CPU (4 threads, shared with the tabr queue), proxy XGB (depth 8, colsample .5, lambda 10, max_bin 128) on the sid cache: 584 numeric + 49 user x video embedding dots. Test side = sid's 250k test sample (out/sid/te_*.npy). Code: work/drift/ (common.py, av2.py, decay.py, rec.py, qbands.py).
- (1) Adversarial validation at MATCHED clock hours (av2.py). Pairs of 6h bands 24/48/72h apart, 30k vs 30k, 3-fold OOF AUC. Excluded: feature3 (= hour of day) and feature57/58/59. No other column separates days (all single-column AUCs <= 0.9; feature58/59 only 0.516, so not event timestamps).

| gap | train vs train | train vs test |
|---|---|---|
| 24h | 0.966 (n=4) | 0.965 (n=4) |
| 48h | 0.970 (n=4) | 0.963 (n=3) |
| 72h | n/a | 0.968 (n=4) |

  - Test is exactly as far from train as one train day is from the next, and the shift does not grow with the gap. There is NO test-specific shift.
  - Whole-day AV (train [48,72h) vs test [72,96h)): 0.966. It is driven by the popularity-counter block feature255-286, each only mildly shifted (1-col AUC 0.56-0.62): daily content turnover.
  - The counters do not trend with time. They follow a 12h day/night cycle (e.g. feature279 median ~400k at night, ~50k by day), and test repeats it. One exception: the first test night [72,84h), where these counters sit at their top-decile level for most rows (feature279 median 5.1M), probably a dominant item. Step 2 (counter ratios) was SKIPPED: its premise (counters drift) is false.
  - Test quirk: band [96,102h) (Oct 29 18:00-24:00) has 1 row in the 250k sample, i.e. test has a ~6h hole. That train-vs-test pair (AUC 0.166) is excluded above.
  - av.py (v1) is confounded and superseded: its 0.985 AUC came from hour of day, and its "clock columns" were constant columns ranked in time order by a tie bug, since fixed. Its log is kept as av_v1_confounded.log.
- (3a) Horizon decay (decay.py). The same target rows (train [60,72h), 434k rows) are scored by proxies fit on 12h windows at growing distance (150k rows each, fixed 400 rounds, no early stopping):

| horizon | AUC | vs 0-12h |
|---|---|---|
| 0-12h | 0.81914 | n/a |
| 12-24h | 0.81911 | -0.00003 |
| 24-36h | 0.81877 | -0.00037 |
| 36-48h | 0.81849 | -0.00065 |
| 48-60h | 0.81692 | -0.00222 |

  - Flat to ~36h, then the decay speeds up. A quarter of test is beyond 60h.
  - Rough estimate: the test-vs-CV horizon difference explains ~0.0005-0.0015 of the -0.0055 gap. The rest is not explained by drift or horizon; the likeliest remaining reading is that the public test days are simply harder (Arsen's notebook shows the same -0.0065 drop).
  - Caveat: the 48-60h point uses the first 12h of data, where history features may be less mature.
- (3b) Recency sample weights (rec.py). w = 0.5^((t_fitend - t)/half_life). Fit = 200k sampled rows, all valid rows scored; same rows and seed for every arm; lr 0.15, early stopping 50 on a 100k valid sample. FAR = fit [0,30h), valid [54,72h), horizon 24-42h (mimics test).

| arm | FAR | K1 | V1 | K3 | V2 | 4-fold mean | up |
|---|---|---|---|---|---|---|---|
| none (AUC) | 0.82979 | 0.82974 | 0.82928 | 0.83099 | 0.83062 | n/a | n/a |
| hl24 | -0.00014 | +0.00089 | +0.00037 | -0.00062 | +0.00160 | +0.00056 | 3/4 |
| hl12 | +0.00024 | +0.00045 | -0.00027 | -0.00133 | +0.00058 | -0.00014 | 2/4 |

  - hl24 numerically passes +0.0003 with 3/4 folds up on the proxy. It is NOT verified:
    - early stopping lands at 18-45 trees, so per-fold deltas carry large early-stopping noise (swing -0.0006 to +0.0016);
    - the test-like FAR fold shows no gain (-0.00014);
    - the gain concentrates where the horizon is shortest (V2).
  - Not adopted. A sid champion run with half_life_h=24 (GPU) would be the real test. That is Siddhant's call.
- Verdict: the gap is not a fixable distribution shift. No change to any leg or to the merge. Nothing submitted, no GPU used.
- Verified by: roc_auc_score on the stated rows; same sampled rows/seeds across arms; band row counts checked. sha256 (first 8): av2.json b63d3586, decay.json 22a512cd, rec.json 963ec41a.

## 2026-11-24 23:50 - Claude Code (research) - Public notebook pull #2 (Arsen v2, aryadev7 exp54, Kunal v3) + LB structure
- What: `kaggle kernels list --competition sharechat`: 4 public notebooks. New or changed since 2026-11-23:
  - arsen123: updated 2026-11-24 10:07, plus its module kernel;
  - aryadev7/exp54: new;
  - kunalinfinite/sharechat-fast-xgb-v3: never pulled before.
  - avikdas567 unchanged.
  - Pulled read-only into others/ (SOURCE.md per folder). The embedded sources were extracted as data, never executed. Each was read by a separate reader.
- LB structure (leaderboard download, 110 teams):
  - 45 teams at 0.867-0.923, then a cliff. Nobody between 0.8361 and 0.8678.
  - The compliant cluster is very tight: #46 Salty Taro 0.83609 ... #62 us 0.83495. Many teams sit at 0.8351-0.8354, probably forks of Arsen's public notebook.
  - Our gap to the compliant lead is 0.0011. The 0.87+ group is consistent with request/slate cross-row signal (prize-ineligible per CONTEXT.md).
  - Arsen's team itself shows 0.88621 while his row-independent notebook scores 0.835.
- **Arsen v2** (public .83507, compliant):
  - Features unchanged from v1.
  - New models: XGB depth 3 (lr .025, mcw 20, colsample .8, lambda 10, <=3500 rounds); LightGBM 31 leaves with ordinal category codes; three TabM-mini (`tabm` package, PLE) variants: rich, raw (448 emb dims) and top250 (top-250 by XGB gain).
  - Equal-weight mean of 5; Caruana on half-days did not beat equal weights.
  - On his final-24h split (fit before Oct 27 18:00 = 1.01M rows, about our K3): d3 .84050, LGB .84050, mini rich .84057, raw .84051, **top250 .84102**, mean **.84162**.
  - For comparison our K3: xgb .84076, TabM c5 .84030, Caruana blend .84128-.84136.
  - So his TabM-mini top250 is the strongest single model seen on a K3-like split, and his blend beats ours there by about +0.0003 (his numbers use oracle early stopping and epoch choice on that day, as ours do).
- **aryadev7 exp54** (no scores saved):
  - Leave-one-day-out ID target encodings + counts (user/f18/creator/post), KMeans content-cluster encodings, creator debut rate.
  - 14 XGB + 10 CatBoost + 14 MLPs (two-tower u*p, PLE, pairwise AUC loss).
  - Overlap with our tested set: ID TE/counts were tested on our XGB (sid W1, <= +0.00014) and are being rebuilt as LightGBM legs by the sid line now; pairwise aux losses are dead in nn-pipeline. New to us: content-cluster encodings + creator debut rate (cold-post features).
- **Kunal v3** (public .83383, notebook never executed): XGB with hashed IDs, raw embedding dims, per-dimension u*v for the 7 matched pairs (claimed +0.00014, confounded with depth). Hadamard-type features were already tested here (slightly negative). Nothing worth GPU time.
- Next: rebuild Arsen's 5 models on our 4 folds (per-fold category maps) -> Caruana with our legs. Needs GPU (tabm/torch); waits on Siddhant's GO and the GPU slot (tabr2-screen holds it).
- Verified by: kaggle CLI listings, LB csv; code read only (others/*/SOURCE.md carry the per-notebook detail).

## 2026-11-25 00:05 - Claude Code (stack) - Level-2 stacker on the merge legs: every arm <= Caruana; path closed
- What: a stacker on the 4 merge legs (xgb, cb, nn, tf; fold preds from work/merge/legs.json), against the Caruana logit blend fit on the same block. Siddhant picked this at 23:30 (endgame step 2). CPU only, local, ~6 min total. Code: work/stack/stack.py.
- Protocol (declared before any result, work/stack/README.md):
  - H1: fit K1 [600k,800k) -> score V1 [800k,N).
  - H2: fit K3 [1.0M,1.15M) -> score V2 [1.15M,N).
  - H3: fit K1 [600k,800k) + V1 [800k,1.0M) + K3 [1.0M,1.15M) -> score V2 [1.15M,N). Deployment-like: older fold models -> newer model.
  - Keep: H1 and H2 both up, mean >= +0.0001, and H3 up.
- Caruana baseline reproduced exactly: H1 0.83967, H2 0.84139 (= #119); H3 0.84144.
- Results, AUC delta vs Caruana (the 4 time quarters of each test window move the same way):

| arm | what | H1 | H2 | H3 |
|---|---|---|---|---|
| lr | logistic regression on the 4 logits | -0.00001 | -0.00000 | +0.00000 |
| spl | LR on per-leg cubic splines (per-leg transforms) | -0.00010 | -0.00011 | +0.00001 |
| lgb | LightGBM on logits, monotone, 7 leaves | -0.00024 | -0.00029 | -0.00012 |
| lgbm | lgb + meta (hour, top-author flag, null-emb count, feature22/25, leg std, xgb-nn) | -0.00050 | -0.00066 | -0.00013 |
| res | LightGBM residual on the Caruana logit (init_score), 4 leaves, lr .01 | +0.00000 | +0.00001 | +0.00000 |
| resm | res + meta | -0.00003 | -0.00003 | -0.00000 |

- Verdict: nothing kept, path closed. Combined linearly, the 4 legs leave no non-linear or row-conditional signal: the residual model on top of Caruana finds 0, and every freer model loses. Trees that must rebuild the linear blend lose 0.0001-0.0003. Meta features add overfit that the next window punishes (-0.0005 to -0.0007).
- Implication for the endgame: the blend is capped by the legs, not by the combiner. The next gains need a stronger or new leg, or a fix to the CV->public gap.
- Verified by: roc_auc_score against out/sid/y.npy on each scheme's score rows; leg pred lengths asserted; Caruana reproduces #119 to 5 decimals. Result JSONs (sha256, first 8): stack_*_ed380f.json 57524965 (car, lr), stack_*_b59087.json a7118df3 (car, spl, lgb, lgbm), stack_*_684007.json c4709494 (car, res, resm). LOG heading count = 121 before this entry.

## 2026-11-25 00:20 - Claude Code - Dreaming pass #10 (early, Siddhant's request: "why did Arsen beat us, how did we not get there sooner")
- Claimed 23:55 (board/20261124-2355-claudecode-dreaming-pass-10.md). LOG count 122 at claim (watermark #128). Re-read: all entries, filtered for Arsen / public-code / blend-strength history; #119-#122 in full.
- Measurement (this pass): our merge legs' K3 predictions re-scored on Arsen's exact validation rows (fit < 2026-10-27 18:00 = 1,010,303 rows, his 1,010,299; valid 527,335).

| model | ours | Arsen v2 |
|---|---|---|
| best GBDT | xgb 0.84077 | XGB d3 0.84050, LGB 0.84050 |
| best NN | TabM c5 0.84032 | TabM-mini top250 0.84102, rich 0.84057, raw 0.84051 |
| other legs | tf 0.83979, cb 0.83956 | n/a |
| blend | Caruana 4-leg 0.84129, 7-leg 0.84137, equal mean 0.84118 | equal mean of 5: 0.84162 |

- Why he is ahead (+0.00033 on validation, +0.00012 on public: .83507 vs .83495; his v1 .83537 = +0.00042):
  1. **NN strength.** His best NN beats ours by +0.0007 (0.84102 vs 0.84032), from two changes our nn line never tried: the `tabm-mini` architecture and top-250 input selection by XGB gain. Every nn-pipeline input screen ADDED inputs (W4 "inputs saturated, all discard"); none removed any.
  2. **Depth of strong legs.** He has 5 legs within 0.0005 of each other (0.8405-0.8410). We have 2 strong legs (xgb, nn) plus 2 at -0.0010..-0.0012 (cb, tf). A blend gains from several strong, partly different legs; our third and fourth legs are too weak to add much.
  3. **Not the blend method.** On his split Caruana beats equal weights for us (0.84129 vs 0.84118), and the stacker (LOG 00:05) finds nothing. **Not features either:** our XGB beats his.
  - Caveat: his numbers pick epochs, rounds and the top-250 set on the scored day (oracle). Our xgb/cb/tf are oracle too, c5 is fixed-epoch. So part of his NN edge may be selection.
- Why we did not get there sooner (timeline from LOG):
  - **Nov 20-22:** Arsen's compliant notebook was public at 0.83537 (v1, 8 models, MIT source). The hive downloaded it on day one (LOG Nov 23 03:00).
  - **Nov 23 until 15:53:** spent on a 5-block LightGBM harness whose FE verdicts were invalid (native-categorical LGB capped at ~60 trees). Public best stayed 0.81647.
  - **Nov 23 15:53:** research pass read Arsen's full source and concluded "nearly all of the gap is one well-built GBDT". It ranked porting his features and his TabM recipe as items, not forking his pipeline as the champion. Pieces then went to separate paths: TabM -> nn-pipeline (worked at once: NN v0 beat our XGB, 16:40), features -> sid XGB.
  - **Nov 23 16:40 to Nov 24 13:05:** no walk-forward model was submitted for ~20h; the merge path sat unowned ~17h (pass #8). The first read was 0.83495, still below Arsen's v1 0.83537.
  - **Nov 24:** most GPU hours and dollars went to legs that ended with ~0-6% blend weight: transformer (13 arms, ~$13, weight .03-.06), NN2 PairTower, DCN, TabR, retrieval/dcnv2 sandboxes. Arsen's own gains came from cheap variants of families he already had (shallower XGB, LightGBM, TabM-mini, top-k selection).
  - **Nov 24 10:07:** Arsen v2 was published. We pulled it at 23:40 (13.5h later); there was no daily public-code re-pull.
- Allocation (PATHS pass #10 notes):
  1. NEW fork `arsen-port`: Arsen v2's 5 models on our 4 folds -> Caruana with our legs. Highest expected value left; GPU, waits on Siddhant's GO + the GPU slot.
  2. merge KEEP (assembly). stack CLOSED (#122). nn-pipeline: ownerless; the tabm-mini/top-k lever is covered by arsen-port.
  3. Everything else stays starved/closed as in pass #9.
- Heuristics now wrong:
  - "The NN inputs are saturated" (W4): only additions were tested, never removals.
  - "Diversity must come from new architectures" (transformer/DCN/TabR/PairTower bets): the measured blend gains came from strong variants of existing families.
- LESSONS +3. Watermark: last pass = #123 (this entry), next due #133.
- Verified by: roc_auc_score on out/sid/y.npy rows [1,010,303, N) with the merge legs' K3 files via work/merge/caruana.py loaders; Arsen's numbers from his notebook (cell 8), not re-run.

## 2026-11-25 00:45 - Claude Code - Process change: V2 is the only CV (Siddhant)
- What: Siddhant, in chat: "from now on only use the v2 fold ... is the only CV, we do not need to waste GPU on this walkforward CV style".
- Applied:
  - AGENTS.md greedy rule and COMPUTE.md keep rule now read "+0.0003 on V2" (was 4 folds, 3/4 up).
  - STATUS.md CV-rule line; human/notes/20261125-0045-siddhant-v2-only-cv.md; board post.
- Blend selection without K1/K3: Caruana weights picked on V2 rows [1.15M, 1,343,819), scored on [1,343,819, N).
- Old 4-fold results stay as history; nothing re-run.

## 2026-11-25 00:40 - Claude Code (tabr) - TabR fixes: solo +0.0022 on merge folds, but blend gate FAIL (H2 -0.00001) -> path closed
- Path: tabr (claimed 18:15, Siddhant: implement the 5 listed fixes, CPU only at 100-300k rows; then GPU screen on his 23:35 OK).
- Local CPU sandbox (work/tabr/tabr_local.py; 2 local folds at the merge cut points: fit = 150k rows before F, valid = next 60k; single seed; last-epoch AUC pre-declared; numbers rank TabR variants only):

| arm | change (cumulative) | K3 | V2 | mean | delta |
|---|---|---|---|---|---|
| A0 | merge-2 TabR recipe (Muse) | 0.82968 | 0.82718 | 0.82843 | |
| A1 | + self-match exclusion | 0.82954 | 0.82719 | 0.82837 | -0.00006 vs A0 |
| A2 | + bank = all fit rows (50% sampled per batch) | 0.82938 | 0.82938 | 0.82938 | +0.00101 vs A1 (1/2) |
| A3 | + TabM PLE encoding (32 bins, d 8) | 0.83278 | 0.82821 | 0.83049 | +0.00111 vs A2; +0.00206 vs A0 (2/2) |
| A4 | A3 + paper TabR arch (W_K, -L2 sim, W_Y(y)+T(k-k_i), m 96), lr 1e-3 | 0.83107 | 0.82647 | 0.82877 | -0.00172 vs A3 |
| A5 | A4 at lr 3e-4 + bank refresh/100 steps | 0.82988 | (OOM) | | -0.0029 K3 |
| A6 | A3 + TabM raw embeddings + 16 cats | 0.83001 | 0.82628 | 0.82814 | -0.00235 (0/2): overfits |

  - Seed noise (A3 seeds 0/1): K3 0.83277/0.83279, V2 0.82796/0.82845; 2-seed logit bag 0.83400 / 0.82943 (+0.0012 both), seed corr 0.97.
  - Self-exclusion did nothing because Muse's L2-normalised 64-d keys + MHA give near-uniform attention over 50 neighbours (research item 1).
  - Paper arch with N_E=1 (A7) and A8-A10 (refresh / causal context / k 96) crashed or stalled on memory (another agent's CPU job shares the PC); not rerun after the gate failed.
- GPU screen (Modal modal-acct-b, app tabr2-screen, 1 A10G, 23:39-00:23 IST, ~45 min, ~$0.9): A3 recipe on the merge fold contract (fit [0,F), valid [F,N)), K3 + V2, seeds 0/1, fixed epoch 5 (declared before results). Inputs rebuilt from the cache: 795 cols, fit-window stats. CPU end-to-end test incl. bit-identical kill/resume passes (test_tabr_modal_cpu.py).

| leg | K3 | V2 |
|---|---|---|
| tabr (merge-2, 2-seed bag) | 0.83686 | 0.83695 |
| **tabr2 seed 0 / seed 1** | 0.83812 / 0.83867 | 0.83835 / 0.83913 |
| **tabr2 2-seed bag** | **0.83904** (+0.00218) | **0.83932** (+0.00237) |
| nn (TabM c5) / xgb | 0.84030 / 0.84076 | 0.84034 / 0.84100 |

- Blend gate (declared before the result: base4 + tabr2 must gain >= +0.0002 on H2 = select K3[1.0M,1.15M), score V2[1.15M,N); work/tabr/h2_check.py, reproduces LOG #119 base4 0.84139 / 7-leg 0.84126):
  - base4 0.84139; base4+tabr (old) 0.84137; **base4+tabr2 0.84138 (-0.00001), weight 0.02 -> FAIL**; 7-leg with tabr2 in place of tabr 0.84126 (+0.00000, weight 0).
  - Reading: the fixes made TabR a better NN, and a more similar one: V2 logit corr with nn 0.9715 -> 0.9816, tf 0.9771 -> 0.9864, xgb 0.9742 -> 0.9799. Solo gain was bought with diversity; the blend sees nothing new.
- Verdict: path CLOSED. No 4-fold / 6-seed run, no full fit (~$8-10 not spent). Champion unchanged.
- Artifacts: out/tabr/screen/A3/{K3,V2}/s{0,1}_ep{3,4,5}_va.npy (ep5 sha256 first 12: K3 s0 9aafed2da15b, K3 s1 6e6db9731132, V2 s0 c82c65759165, V2 s1 7ece319adc4f); same files on bruno volume sid-sharechat /tabr2/A3/. h2_check.json 7768bcad. Local sandbox JSONs in work/tabr/results/.
- Verified by: sklearn roc_auc_score against out/sid/y.npy on the fold valid rows (lengths asserted), same Caruana code as work/merge/caruana.py. Compliance: bank = fit-window train rows only; request_id never read; batch-independence check (float64 search) max diff 6e-8.

## 2026-11-25 01:25 - Claude Code (sid) - 3 LightGBM legs with different ID encodings: built + smoke-tested, ON HOLD (Siddhant 23:55)
- What: Siddhant asked for 3 LightGBM models, each with its own ID-column encoding + params, blended carefully with the sid XGB champion. CPU only (Modal modal-acct-b, 16-core containers).
  - A_native: the 18 raw ID codes as LightGBM categoricals (rare/unseen bucket, cat_smooth 50, min_data_per_group 200), leaves 127.
  - B_count: out-of-block counts (cnt_core + cnt_all), leaves 255, depth 12, ff .35.
  - C_te: out-of-block smoothed TE (te + cross_te), leaves 63, path_smooth 20.
  - All three on the XGB+pca 1771ead8 feature set (797 cols). For reference: in sid W1 none of these encodings passed the keep rule when added to XGB.
- Done: ID blocks built on K1/V1/K3/V2 (sid-xgb build_features). Smoke on a K3 slice (100k fit / 50k valid, not a verdict): A 0.8336 @36 iters (the old native-ID early-stop symptom), B 0.8361 @180, C 0.8359 @127. Spend ~$1.0 (log says $1.46, an upper bound).
- Compute rule change (Siddhant ~23:25, explicit revocation, modal-acct-b ONLY): <= 1 GPU + <= 3 CPU containers at once (board/20261124-2330-claudecode-sid-lgb-legs.md).
- Expected gain given to Siddhant: +0.0001..+0.0003 over XGB+CatBoost. ON HOLD while the arsen-blend GPU work runs. When resumed: V2 only (00:45 rule).
- Code: sid/sid_lgb_modal.py (app sid-lgb), sid/lgb_lab.py. Nothing submitted.

## 2026-11-25 01:25 - Claude Code (realmlp) - RealMLP path opened (Siddhant): V2 data on modal-acct-c, CPU smoke OK, GPU smoke running
- Why: Siddhant asked which NN architectures exist beyond TabM. Hive history: TabM c5 (0.8395 4-fold), transformer, PairTower, DCN/DCN-v2, TabR/ModernNCA, plain MLPs; all below TabM solo. Best untried: RealMLP (Holzmueller et al., NeurIPS 2024). TabArena v0.1: RealMLP (T+E) 1569 Elo vs TabM (T+E) 1552 vs CatBoost (T) 1475, but TabArena excludes >250k-row datasets. Siddhant: "make RealMLP, lock in on it", workspace modal-acct-c, cheapest GPU, perfect the code under $1, then ONE V2 run.
- Data: work/realmlp/prep_v2.py builds the V2 matrix locally from the sid cache + bruno blocks: the 797 XGB+pca columns (584 num + hour + 2 null flags + emb_cross 49 + latent 49 + emb_pca 112), plus 8 low-card ID categoricals (<= 64 levels in fit rows, fit-frequency codes, unseen -> 0). All statistics fit-window only (out-of-block for fit rows). Sanity valid AUCs: latent_u4_v6 0.7773, feature54 0.3356 (inverted), latent_u6_v3 0.7384; NaN 0.14% of cells (filled with fit-row medians in the trainer), max |x| 1.8e12 (RealMLP robust scale + smooth clip).
  - Uploaded to modal-acct-c volume realmlp-sharechat /v2 (X.npy 4.6 GiB, 416 s). Git Bash rewrote "/v2" to "C:/Program Files/Git/v2"; fixed with server-side `modal volume cp` + rm.
- Code: work/realmlp/rmlp_core.py (shared trainer: pytabkit 1.8.0 RealMLP_TD_Classifier, best epoch restored by valid AUC, saves preds + result + pickled model), realmlp_modal.py (app realmlp, gpu ["L4","T4"], max_containers 1), launch.py, smoke_local.py.
- CPU smoke (free, local torch 2.5.1 venv out/rv): 20k fit / 10k valid, 2 epochs: valid AUC 0.7067 -> 0.7960, best epoch restored, model pickled. SMOKE OK.
- GPU: the L4-only call sat 8 min with backlog 1 and 0 runners (no L4 capacity on this workspace); stopped, $0. With gpu=["L4","T4"] a ping got a Tesla T4 in 15 s. Modal client needs MODAL_IMAGE_BUILDER_VERSION=2025.06 on this workspace (default 2026.10 too new).
- Spend on modal-acct-c so far: ~$0.01 (ping). Nothing trained on full V2 yet; no test predictions.

## 2026-11-25 01:35 - Claude Code - Dreaming pass #11 (early, Siddhant's request: "log all your work so far and run a dream pass")
- Claimed 01:30 (board/20261125-0130-claudecode-dreaming-pass-11.md). LOG count 127 at claim (last pass #123, due #133). Re-read: #123-#127 in full (everything since pass #10), plus the NN-architecture history in PATHS rows and LESSONS for the RealMLP allocation.
- What paid off since #10: nothing new verified on V2. tabr's fixes were real solo (+0.0022) but failed the blend gate (-0.00001, weight 0.02, corr 0.98 with nn/tf). The stacker closed at #122.
- Where effort went: tabr GPU screen ~$0.9 (closed); sid LGB legs ~$1 (built, smoked, on hold); RealMLP setup ~45 min wall on Modal tooling (upload path rewrite, image builder, no L4), $0.01.
- Allocation (PATHS pass #11 notes): arsen-port first; realmlp fixed budget (code < $1 + ONE V2 run, then the V2-half blend gate before any more spend); merge KEEP; sid-lgb-legs parked; tabr/stack dead; dcn parked.
- Heuristics now wrong: 4-fold keep rule (V2 only since 00:45); "a new Modal workspace behaves like the old ones".
- LESSONS +1 section (4 tooling rules). PATHS: +realmlp, +sid-lgb-legs rows. Watermark: last pass = #128 (this entry), next due #138.

## 2026-11-25 02:05 - Claude Code (realmlp) - RealMLP full V2 run 1: solo 0.83971 (-0.0006 vs TabM c5), blend gate FAIL (+0.00001)
- Screen round 1 (modal-acct-c, Tesla T4; 300k random fit rows, ALL 387,638 V2 valid rows, 6 epochs, best epoch by valid AUC = last in every run):
  - s_A RealMLP-TD defaults, batch 1024: 0.83625; s_A seed 1: 0.83668 (seed spread 0.0004; baseline = mean 0.83647).
  - label smoothing off 0.83673 (+0.0003, noise); **n_ens=4 0.83736 (+0.0009, 2.6x time)**; batch 256 0.83637 (-0.0001, 1.8x time).
  - A first attempt crashed on a read-only memmap slice in the full-valid path (np.asarray of a memmap slice is a view); fixed with np.array. Cost $0.01.
- **Full V2 run 1 (v2_r1_ens4):** RealMLP-TD defaults + n_ens 4, batch 1024, 8 epochs, all 1.15M fit rows, valid = all V2 rows, 797 numerics + 8 low-card cats.
  - V2 AUC by epoch: 0.83382 0.83546 0.83599 0.83776 0.83680 0.83720 0.83899 **0.83971** (best = last epoch; still rising).
  - Reference on the same rows: xgb 0.84100, TabM c5 (nn) 0.84034, tf 0.83994, cb 0.83978.
  - 8.7 min fit on a T4, 11.3 min call wall, ~$0.26. Model pickled on the volume (realmlp-sharechat /runs/v2_r1_ens4/). va_pred sha256 e236e6003768.
- **Blend gate (declared before the result: ours 4 + RealMLP >= +0.0003 on V2 half 2, weights picked on half 1; work/realmlp/blend_gate.py):** ours4 0.84154 -> +r1 0.84155 (+0.00001), weight 0.02 -> **FAIL**.
  - Why: label smoothing (eps 0.1) squeezes RealMLP logits (std 0.58 vs ~2.0 for the other legs), so Pearson logit corr reads 0.84-0.87 and logit-averaging Caruana barely moves. Spearman with the legs is 0.987-0.990 (nn 0.9895): on ranking it is a near-copy. Scale-matched blend: weight picked on half 1 = 0 (best possible on half 2 +0.0001 at w 0.2).
  - Reading: same inputs as xgb -> converges to the same ranking (the tabr pattern, LESSONS 2026-11-25). Value now needs solo strength above the nn leg, not diversity.
- Spend modal-acct-c so far ~$0.5. Round 2 (12 arms: 12 epochs, top-100/250 inputs, + raw 448 embedding dims, width 512, dropout 0/0.3, lr .02/.08, PBLD sigma/width) running.
- Verified by: sklearn roc_auc_score against out/sid/y.npy rows [1.15M, N) (same y as the merge loaders), lengths asserted; Caruana code copied from work/arsen_port/blend_v2.py.

## 2026-11-25 02:15 - Claude Code (realmlp) - RealMLP screen round 2: 12 arms, none beats seed noise; 12 epochs and raw embedding dims do not help at 300k rows
- Setup: modal-acct-c Tesla T4; 300k random fit rows, ALL 387,638 V2 valid rows, 6 epochs, n_ens 1, one change each. Baseline = round-1 defaults mean 0.83647 (seed spread 0.0004). 12.1 min, ~$0.28.

| arm | change | V2 AUC | delta |
|---|---|---|---|
| s2_top100 | top-100 numerics by XGB V2 gain (+112 PCs + 8 cats = 220 cols) | 0.83606 | -0.00041 |
| s2_top250 | top-250 numerics (370 cols) | 0.83645 | -0.00002 |
| s2_w512 | hidden 512x3 | 0.83671 | +0.00024 |
| s2_drop0 / s2_drop30 | dropout 0 / 0.3 (default 0.15) | 0.83620 / 0.83619 | -0.00027 / -0.00028 |
| s2_sig05 | PBLD sigma 0.05 (default 0.1) | 0.83641 | -0.00006 |
| s2_plr32 | PBLD hidden 32 (default 16) | 0.83637 | -0.00010 |
| s2_lr02 / s2_lr08 | lr 0.02 / 0.08 (default 0.04) | 0.83603 / 0.83661 | -0.00044 / +0.00014 |
| s2_ep12 | 12 epochs (default here 6) | 0.83602 | -0.00045 |
| s2_raw | + 448 raw user/video embedding dims (1,253 cols) | 0.83629 | -0.00018 |
| s2_raw_top250 | raw dims + top-250 numerics | 0.83568 | -0.00079 |

- Reading: RealMLP-TD defaults sit at a flat optimum on this surface; only the internal ensemble (round 1, +0.0009) moved the score. Feature analysis (XGB V2 gain: top 25 of 685 = 79%, top 250 = 93%) did not translate into a top-k gain for RealMLP, unlike Arsen's TabM-mini (+0.00045); raw embedding dims (TabM c5's view) add nothing on top of the 49 cross dots + 49 latent sums + 112 PCs.
- "Best epoch = last epoch" is structural: the coslog4 lr schedule anneals at the end of whatever length is set; the per-epoch curve zig-zags (ep12: .8355 .8315 .8328 .8288 .8350 .8359 .8360). Doubling epochs at 300k gave -0.00045. A full-data 24-epoch run (v2_r2_ep24, ens 4, no label smoothing) is the direct test at 1.15M rows (running).
- Results: modal-acct-c realmlp-sharechat /runs/s2_*/result.json (+ va_pred.npy). Spend modal-acct-c ~$0.78.

## 2026-11-25 02:25 - Claude Code - Dreaming pass #12 (early, Siddhant's request: dream pass over the RealMLP work)
- Claimed 02:20 (board/20261125-0220-claudecode-dreaming-pass-12.md). LOG count 130 (last pass #128, due #138). Re-read #126-#130 (everything since pass #11) and the tabr/TabM history the realmlp verdicts lean on (#125, LESSONS 25 Nov).
- Paid off: free local CPU smoke + $0.01-0.07 GPU smokes caught the NaN gap, the read-only memmap bug and two Modal tooling faults before any full run; the internal ensemble (+0.0009); T4 pricing (full V2 run ~$0.26).
- Hours/money died: ~45 min tooling on a fresh workspace; 22 one-change recipe arms at 300k rows, all inside seed noise (~$0.45).
- Allocation (PATHS pass #12 notes): realmlp small budget for the 24-epoch full run + the ensemble axis at full scale; recipe screens on the 797-column surface starved; blend gate decides entry; arsen-port first overall.
- Heuristics now wrong: "every epoch rises -> spam epochs" (coslog4 anneals at the end of any length; 2x epochs at 300k -0.00045); "low Pearson logit corr = diversity" (label-smoothing scale; Spearman 0.99).
- LESSONS +1 section (5 rules). Watermark: last pass = #131 (this entry), next due #141.

## 2026-11-25 02:20 - Claude Code (arsen-port) - Arsen v2's 5 models on V2 (his code unchanged) + full refits; merge-3 blend +0.00043 held-out
- Time fix: my LOG entries headed 00:20 (dreaming pass #10) and 00:45 (V2-only CV) were written ~23:55-00:10; the clock was ~30 min behind my labels.
- What:
  - Arsen v2 pipeline (others/arsen123/modules-v2-20261124/extracted, MIT), every script unchanged; only `--cutoff 2026-10-28 04:47:06.843` (= exactly 1,150,000 fit rows, our V2).
  - His step order and arguments from reproduce_mini.py: features -> XGB d3 -> LGB ordinal -> TabM-mini rich / raw / top250, each validated on V2 and then refit on all train rows with the V2 round/epoch count.
- Where:
  - Modal modal-acct-k, app arsen-v2 (work/arsen_port/arsen_modal.py), one GPU container, 00:53-02:01 (~64 min container time, est. ~$2-3 incl. smoke runs). Every step checkpointed to tf-sharechat:/arsen_v2.
  - Two launch bugs, fixed before any real step ran: a source path that did not exist in the container, and a warm container reusing the smoke run's working folder (fixed with a fresh working dir per call).
- V2 AUC (his early stopping / epoch pick on V2, like our xgb/cb):

| model | V2 AUC | best rounds / epochs |
|---|---|---|
| XGB d3 | 0.84063 | 2176 rounds |
| LGB ordinal | 0.84077 | 871 rounds |
| TabM-mini rich | 0.84072 | 5 epochs |
| TabM-mini raw | 0.84061 | 6 epochs |
| TabM-mini top250 | **0.84109** | 12 epochs |

  For comparison, our xgb 0.84100, nn c5 0.84034, tf 0.83994, cb 0.83978.
- Blend (work/arsen_port/blend_v2.py): weights picked on V2 rows [1.15M, 1,343,819), AUC on [1,343,819, N):

| arm | held-out AUC | vs current |
|---|---|---|
| our current submitted weights | 0.84159 | n/a |
| Caruana ours 4 | 0.84154 | -0.00006 |
| equal mean Arsen 5 | 0.84195 | +0.00036 |
| equal mean all 9 | 0.84190 | +0.00030 |
| Caruana Arsen 5 | 0.84199 | +0.00040 |
| **Caruana ours 4 + Arsen 5** | **0.84202** | **+0.00043** |

- Final weights (Caruana on all V2, in-sample 0.84184): xgb .190, cb .071, nn .048, lgb31ord .143, miniraw101 .262, minitop250 .286.
- Submission: out/merge/submission_41389bd6.csv (sha256 71d5c1b89411...), built by make_sub.py from the full-refit test CSVs; 1,037,090 rows, ids = sample_submission. Test logit corr 0.973-0.995. NOT submitted (waits on Siddhant's final yes).
- Saved: out/arsen_v2/<model>/{v2,full}/ (models, preds, reports, MANIFEST.md); our legs in out/registry/ (MANIFEST.md, 153 files). Arsen legs registered in work/merge/legs.json (V2 fold only).
- Verified by: roc_auc_score on out/sid/y.npy rows [1.15M, N); his own reports agree to 5 decimals. results json sha256 60219c5b.
- Caveat: Arsen's legs and our xgb/cb choose rounds/epochs on V2 itself, so their held-out-half scores are slightly optimistic; c5 is fixed-epoch.
- Next (Siddhant 02:05): TabR v2 full refit (queued by the tabr session) and RealMLP join the next ensemble regardless of CV; the 5 public submissions decide.

## 2026-11-25 02:30 - Claude Code (tabr) - path dream pass + V2 feature analysis + deep web research + neighbour diagnostic (CPU, free)
- Ask (Siddhant ~02:00): log and dream-pass the whole tabr path, then research (feature analysis, architecture, web) on what else could raise TabR. Path-level review; the hive's counter-driven dreaming pass is separate.
- Dream pass: work/tabr/DREAM_PASS.md. Paid off: 2-fold GPU screen before scaling (~$0.9 vs ~$8-10), pre-declared gate/epoch, seed-noise check, the CPU test that caught batch-shape-dependent float32 kNN at test time. Hours died: CPU kNN sandbox (16-40 min/arm, 4/11 arms crashed on memory), paper-faithful TabR (~2 h, all negative), TabM inputs (overfit). Heuristics now wrong: "a retrieval leg is diverse", "fixing defects raises blend value", "self-match leak is the big bug".
- Feature / segment analysis (work/tabr/analysis_v2.py -> results/analysis_v2.json; V2 valid rows, tabr2 2-seed bag vs base4 V2-half weights):
  - tabr2 - nn AUC is -0.0004..-0.0057 in nearly every segment (user / item / author novelty, hour block, time sextile, emb nulls, blend confidence, top author vs rest). One exception: authors unseen in the fit window (5% of rows) tabr2 0.8069 vs nn 0.8056, mix10 +0.00018 there.
  - Disagreement d = logit(tabr2) - logit(base4): std 0.42, corr with base4 residual -0.0012 (top author -0.0014, rest -0.0011) = noise. Driven by the 408-419 family (|spearman| 0.17-0.24) + 54/56 + 496-515.
- Deep web research (sub-agent): work/tabr/RESEARCH_DEEP.md, 15 ranked ideas with sources. Top: past-only / user-disjoint training candidates; residual retrieval with XGB offset; a fixed collaborative-filtering view; attention sharpening; periodic time embedding. One cited source unverified (flagged).
- Neighbour diagnostic (work/tabr/diag_neighbours.py -> results/diag_neighbours.json; V2 model s0 ep5, bank = fit rows, 3000 train vs 3000 valid queries, top-50): same-user share 0.03% vs 0.00%, same-author 29.9% vs 30.4%, neighbour label mean (pos/neg query) 0.139/0.045 vs 0.157/0.044 -> training context is NOT easier (research hypothesis refuted). Time IS mismatched: train queries 49% future neighbours, median gap 15.5 h; valid 0% future, 34.6 h.
- Re-ranked shortlist if tabr reopens (V2-only, 2-seed screens, V2-half Caruana +0.0003): (1) residual retrieval with XGB offset, (2) past-only + gap candidates with time-gap value embedding, (3) fixed embedding-cosine second context, (4) key-only feature selection. Dropped: user-disjoint masking, periodic time embedding (hour already a feature), TabM heads on TabR, snapshots, decorrelation penalties.
- Allocation: tabr stays CLOSED for the merge; reopen only with a blend-first screen. FULL-fit test preds (running on bruno since 02:03) are an asset for Siddhant's later ensemble tries.

## 2026-11-25 02:40 - Claude Code (realmlp) - RealMLP full V2 run 2 (24 epochs, no label smoothing): 0.83988, peaks at epoch 21; blend +0.00003 (kept under the any-gain rule)
- Run v2_r2_ep24: fit on ALL 1.15M rows before the V2 cut, predict all 387,638 V2 rows; n_ens 4, use_ls False, 24 epochs, batch 1024, else RealMLP-TD defaults; 797 numerics + 8 low-card cats. T4, 21.9 min fit, 23.0 min call, ~$0.53.
  - V2 AUC by epoch: .8360 .8371 .8363 .8377 .8389 .8382 .8371 .8370 .8380 .8391 .8397 .8397 .8391 .8383 .8382 .8378 .8381 .8384 .8388 .8394 **.8399 (ep 21)** .8397 .8386 .8375. Best epoch restored: 21 -> **0.83988** (run 1 0.83971).
  - Epochs 22-24 decline: with label smoothing off it overfits past ~21 epochs; "spam epochs" is exhausted at this size.
  - va_pred sha256 a64be62d2be1...; model pickled on modal-acct-c realmlp-sharechat /runs/v2_r2_ep24/.
- Keep rule changed (Siddhant 02:30, chat): keep ANY positive gain on the honest V2 check (was +0.0003 / +0.0001). work/realmlp/blend_gate.py updated.
- Blend check (Caruana, weights picked on V2 half 1, scored on half 2; ours 4 = xgb/cb/nn/tf 0.84154): +r1 0.84155 (+0.00001, w .02); **+r2 0.84156 (+0.00003, w .02)**; +both 0.84155. Both kept under the new rule; r2 is the RealMLP leg.
  - With label smoothing off the logit corr is the real one: xgb 0.9832, cb 0.9730, nn 0.9894, tf 0.9809 (run 1's 0.84-0.87 was the LS scale artefact).
- Reading: same 797-column surface -> same ranking; RealMLP's blend value is capped near +0.00003 unless it sees information the other legs lack.
- Spend modal-acct-c ~$1.30 (upper bound).

## 2026-11-25 03:08 - Claude Code (realmlp) - RealMLP full V2 run 3 (+39 out-of-block ID encodings): solo 0.83987, blend +0.00006 (best RealMLP leg, kept)
- Run v2_r3_idenc: run 2's recipe (n_ens 4, no label smoothing, batch 1024) at 20 epochs + 39 ID columns from sid's V2 blocks (cnt_core 3 + cnt_all 18 counts, te 9 smoothed TE, cross_te 9 TE crosses; out-of-block for fit rows, whole-fit-window for valid rows, no V2 labels). 844 cols. T4, 19.0 min fit, ~$0.46.
  - Univariate V2 AUC of the new inputs: feature18_te (item) 0.6986, te_feature23_x_feature20 0.6913, te_feature18_x_HOUR 0.6750, feature20_te 0.6711.
  - V2 AUC by epoch: .8369 .8359 .8372 .8386 .8380 .8368 .8378 .8387 .8396 .8396 .8384 .8384 .8378 .8379 .8388 .8392 .8397 **.8399 (ep 18)** .8397 .8390 -> **0.83987** (run 2 0.83988).
  - va_pred sha256 26352f1efeb3...; model on modal-acct-c /runs/v2_r3_idenc/.
- Blend check (any-gain rule; Caruana picked on V2 half 1, scored on half 2; ours 4 0.84154): +r2 0.84156 (+0.00003, w .02); **+r3 0.84159 (+0.00006, w .05)**; +r2+r3 0.84159. Logit corr r3: xgb 0.9836 cb 0.9717 nn 0.9885 tf 0.9817.
  - Reading: the ID view adds no solo AUC but a little diversity (weight .02 -> .05). Best RealMLP V2 leg for blending = v2_r3_idenc.
- Full refit for tonight's submission: requested by the merge session (Siddhant's instruction given there); runner work/realmlp/full_refit.py uses run 2's recipe because the FULL-scheme cnt/te ID blocks are not built. Data transfer bruno -> local -> modal-acct-c in progress (a hung `modal volume get` cost ~18 min).
- Spend modal-acct-c ~$1.76 (upper bound).

## 2026-11-25 04:45 - Claude Code (merge) - Overnight: Arsen v1 (8 models) + RealMLP + TabR full refits; 3 submissions, new public best 0.83529
- Siddhant ~02:40 before sleeping (chat): use the 3 submissions left before the 05:30 IST reset; no Caruana, no CV gate; as many models as possible; one submission must hold all Arsen models + our previous models + RealMLP + TabR; he pre-authorised submitting via the Kaggle CLI.
- Safety net: work/merge/sub_guard.py (deadline guard, armed for 05:05 IST, fills unused slots from out/merge/queue/; Kaggle's list is the source of truth). Not needed: all 3 were submitted by hand at 04:36; guard stopped.
- Training (all saved: V2 preds + full-refit test preds + weights):
  - **Arsen v1, his code unchanged** (others/arsen123/row-local-modules, reproduce_tabm.py args + `--cutoff` V2):

| model | V2 AUC | epochs/rounds |
|---|---|---|
| XGB d5 | 0.84058 | 860 rounds |
| XGB d8 | 0.84042 | 484 rounds |
| CatBoost | 0.83987 | 2461 rounds |
| TabM ple | 0.83993 | 6 epochs |
| TabM ple32 | 0.84019 | 16 epochs |
| TabM rawple | 0.83991 | 6 epochs |
| TabM raw42 | 0.84031 | 4 epochs |
| TabM raw48 | 0.84063 | 6 epochs |

  - Run detail: Modal modal-acct-k, app arsen-v1 (work/arsen_port/arsen_v1_modal.py), 2 chunks 03:10-03:38 and 03:58-04:34 (~64 min container, est. ~$2-3). Outputs sit in tf-sharechat:/arsen_v2 (a rename missed the state path; no collisions); local: out/arsen_v1/<model>/{v2,full}/.
  - **RealMLP full refit** (recipe v2_r2_ep24: n_ens 4, no LS, stop at epoch 21, all 1,537,638 rows), runner work/realmlp/full_refit.py written by the realmlp session, launched from this session on Siddhant's direct instruction.
    - First try: CUDA OOM on a T4 (15 GB). The realmlp session switched the GPU list to L40S/A10G/L4.
    - Second try: L40S, 7.5 min, ~$0.20. out/realmlp/test/realmlp_full.csv (sha256 e0545207a4a0...).
  - **TabR v2 full fit** by the tabr session (2 seeds, epoch 5): out/merge/test/tabr2.csv. Test spearman vs xgb: RealMLP 0.989, TabR 0.987.
- GPU: one job at a time across my chain. A parallel launch (v1 chunk 2 next to RealMLP) was blocked by the auto-mode classifier and then run serially. The tabr session held its GPU until 05:10 on request.
- Submissions (work/merge/build_subs.py, fixed rules, probability space):

| file | what | V2 (info) | public |
|---|---|---|---|
| 1_all_eq.csv | equal prob mean of 19 models: ours 4 + Arsen v2 5 + Arsen v1 8 + tabr2 + realmlp | 0.84174 | **0.83529** (new best) |
| 2_arsen.csv | Arsen only: .5 x v1 (his published weights) + .5 x v2 five | 0.84177 | 0.83526 |
| 3_half.csv | .5 x our c9504da4 blend + .5 x all 13 Arsen | 0.84176 | 0.83525 |
| earlier | c9504da4 (ours 4, Caruana) / 41389bd6 (ours + Arsen v2, Caruana) | 0.84144 / 0.84184 | 0.83495 / 0.83491 |

- Read:
  - Adding Arsen's v1 set moved public by ~+0.0003 (0.8349 -> 0.8353), in all three bets.
  - Our 4 + TabR + RealMLP on top of Arsen-only add only +0.00003 (S1 vs S2): noise.
  - Fixed equal weights did as well as Caruana or better on public. V2 ranked the three bets the same as public, within 0.00005.
  - Gap to the compliant lead (0.83609): -0.0008.
- Verified by: Kaggle public scores (refs 58853719 / 58853729 / 58853734); every test file checked for ids == sample_submission, finite, in [0,1].

## 2026-11-25 10:15 - Claude Code (tabr) - reopened (Siddhant 02:40): 4 ideas + control + combo on V2; best solo C23 0.83959 (+0.00027 vs control), blend +0.00001 vs base4, weight 0 in the full pool

All on V2 only (fit [0,1.15M), valid [1.15M,N)), 2 seeds (0,1), fixed epoch 5, Modal modal-acct-b, ONE container
at a time (launch_screens.sh -> launch_b1b.sh -> launch_combo.sh, each waits for 0 containers on all 6 profiles;
held until 05:10 for the merge chain). Base = A3 (= tabr2: Muse TabR + PLE + self-exclusion + all-fit-rows bank).
Blend check = work/tabr/v2arm_check.py: Caruana picks weights on V2 [1.15M, 1,343,819), scores on [1,343,819, N);
base4 (xgb cb nn tf) = 0.841536, full legs.json pool = 0.842015 (tabr2 weight 0 in both).

| arm | change | solo V2 (seeds) | d vs B0 control | base4+arm d (w) | pool+arm d (w) |
|---|---|---|---|---|---|
| B0_ctrl | none (ext code path) | 0.83932 (0.83835/0.83913) | 0 = A3 exactly | 0 (0) | 0 (0) |
| B1_resid | XGB offset + residual retrieval, zero-init head | 0.83571 (both 0.83571) | -0.00361 | -0.000063 (0.11) | -0.000061 (0.08) |
| B1b_resid_init | same, normal-init head | 0.83571 (both 0.83571) | -0.00361 | -0.000063 (0.11) | -0.000060 (0.08) |
| B2_past | train context past-only, gap ~U(0,24h) + gap embedding | 0.83941 (0.83886/0.83900) | +0.00009 | +0.000002 (0.02) | 0 (0) |
| B3_cf | + user / video CF contexts (PCA-32 of the emb, top-32) | 0.83938 (0.83865/0.83905) | +0.00006 | 0 (0) | 0 (0) |
| B4_keyf | key on top-200 XGB-gain features, body on all | 0.83921 (0.83858/0.83875) | -0.00011 | 0 (0) | 0 (0) |
| C23_past_cf | B2 + B3 (the kept ideas) | **0.83959** (0.83911/0.83905) | **+0.00027** | +0.000007 (0.04) | 0 (0) |

- Keep rule (Siddhant 02:40, any positive V2 gain): B2, B3 kept -> combined as C23; B1, B4 dropped.
  All single-idea deltas are inside seed noise (seed spread up to 0.0008); C23 raised BOTH seeds.
- B1/B1b: the net collapses to the XGB offset (in-container XGB d8/600 rounds: OOF fit AUC 0.8313, valid 0.8357).
  Learned logit correction std 0.0002 / 0.00008; head output weight shrinks 0.13 -> 0.03 during training, train loss
  flat 0.2707 (A3 without offset reaches 0.2605). Same model learns the residual fine on synthetic data (CPU test), and
  offset + A3 logits blend to 0.83998 vs offset 0.83502 on V2 half 2, so the signal exists; cause not found.
- Verdict for the blend: TabR is still capped by the other legs. Better solo (0.83932 -> 0.83959) does not buy weight
  in base4 (0.04, +0.000007) or in the full pool (0).
- Files: preds out/tabr/screen/<arm>/V2/; C23 preds + weights out/registry/tabr_c23/ (MANIFEST; s0 va sha
  2e8719ea0e62, s1 426c59d114d5). No FULL fit of C23 (no blend value; needs Siddhant's OK anyway).
- Spend: bruno ~$6.9 since 05:00 IST (B1-B4, B0, B1b, C23; CF arms 2x time per seed).

## 2026-11-25 10:45 - Claude Code - Dreaming pass #13 (early, Siddhant's request): full LOG re-read #1-#137; allocation for the last 13 hours
- Read: all 137 entries (#1-#137 in three parallel digests + #133-#137 directly).
- Paid off:
  - Day 1-2 surface changes: XGB over capped LGB +0.0104; correct embedding crosses +0.0061 / +0.0054.
  - Walk-forward contract + Caruana merge: +0.018 public.
  - Importing Arsen v1/v2 whole: ~+0.0003 public.
  - Free CPU diagnostics.
- Hours died:
  - Single-leg polish on the shared surface since 24 Nov 14:00, every one blending ~0:
    - transformer ~$13; nn arms ~$9.8; RealMLP ~$3; tabr ~$7.8.
    - stack, PairTower, DCN.
  - Day-1 process losses (Kaggle polling, capped harness, regressions submitted).
- Allocation (PATHS.md notes #13):
  - merge TOP: final picks, 5 slots today.
  - external-code re-pull before the 12:00 cut-off second.
  - every in-house leg path STARVED after 12:00.
  - Allocation only; merge owns combiner and leg choice.
- Heuristics now wrong: solo gain -> blend weight; Caruana > equal weights on public; +0.0003 bar.
- Lessons added: equal weights vs Caruana; zero-weight legs need blend-first screens.
- Concern note: human/tasks/20261125-1045-concern-inhouse-legs-flat.md.
- Watermark: last pass = entry #138 (this), next due #148.

## 2026-11-25 10:50 - Claude Code (hct-odst) - CIBMTR-HCT 11th-place NN ported near-verbatim (ODST + pairwise hinge + aux + SWA) on V2: solo 0.83659, blend weight 0 (dead)
- Why: Siddhant ~10:10 asked for the HCT notebook's NN copied as close to verbatim as possible (`research/final-11th-place-submission.ipynb`, cells 1-3). Its loss parts were already tested on TabM (#56 ranking main loss −0.0008, aux head +0.00002); its network (one ODST soft-tree layer) was not. Run before the 12:00 starve point of pass #13, on his direct go-ahead.
- Port (work/hct_odst/):
  - ODST vendored unedited from pytorch_tabular 1.1.1 (MIT). The package pins numpy<2.
  - Verbatim: cat rule 2<nunique<25 + label encoding, mean impute + NaN indicators + StandardScaler, CatEmbeddings 16->112, Dropout -> ODST(56 trees, depth 6) -> BN -> Dropout -> Linear, aux_cls 56->18->1 (MSE, w 0.2655), hinge margin 0.2588 + 0.1 x group-loss std, Adam lr 0.0646 / wd 2.77e-4, cosine eta_min 6e-3, SWA (swa_lr 1e-5) + BN refresh, batch 2048, seed 50.
  - Forced by the task:
    - pos x neg pairs only;
    - aux target = the label (no time target);
    - groups = 6 time bands;
    - 12 epochs with T_max 9, SWA from epoch 9, 3 anneal epochs (same 45/60, 15/60 proportions);
    - one fit, not a 5-fold average.
  - Input: the RealMLP V2 matrix (797 cols + 8 IDs) -> 783 numeric + 283 NaN indicators + 22 categoricals (14 low-card numerics re-coded as categories).
- Verified on CPU first: both arms end to end on 30k rows; crash/resume bit-identical (max diff 0.0).
- Two GPU-only bugs cost relaunches:
  - torch's CUDA foreach SWA averaging rejects ODST's uint8 init flag. Fixed with Lightning's running-mean avg_fn on float tensors only.
  - map_location="cuda" moved the saved CPU RNG state. Fixed with .cpu().
  - Resume from the epoch checkpoints worked.
- Results (fit [0, 1.15M), all 387,638 V2 valid rows, final SWA weights, no early stopping):

  | arm | V2 AUC (SWA) | best epoch | 2nd half | logit corr xgb / nn | Caruana weight | blend Δ |
  |---|---|---|---|---|---|---|
  | A_verbatim (hinge + group std + aux) | **0.83659** | 0.83674 @ 11 | 0.83749 | 0.976 / 0.972 | 0 | +0.00000 |
  | B_bce (same network, BCE only) | 0.83646 | 0.83693 @ 11 | 0.83726 | 0.983 / 0.982 | 0 | +0.00000 |
  | ref: RealMLP v2_r3_idenc | 0.83987 | - | 0.84040 | 0.984 / 0.989 | 0.05 | +0.00006 |

  Base ours4 half-2 = 0.84154. Same gate as #135: pick on half 1, score on half 2. Keep rule: any gain.
- Reading:
  - The loss makes no difference here (A − B = +0.00013 at SWA, −0.00019 at best epoch).
  - The ODST network is about 0.0045 below xgb and 0.003 below RealMLP. It is the least correlated NN leg so far (0.976), but too weak for any Caruana weight.
  - The HCT jump came from a small censored-survival task with a C-index metric that fits a pairwise loss. None of that carries over.
  - Still rising at epoch 11 (0.8350 -> 0.8367 over the last 3 epochs) as the lr fell, so a longer schedule might add ~0.001. At ~0.0045 behind xgb that cannot buy weight. Not run.
- Spend modal-acct-c: 3 calls ~11.5 min on A10 (the L4 slot was taken) ≈ $0.2. spend.json has only the last call ($0.08); the first two died before logging.
- Artifacts: out/hct_odst/{A_verbatim,B_bce}/{va_pred.npy, va_raw.npy, model.pt, result.json}.
  - va_pred sha256: A f3c6c73a9463…, B a5c635fc7ed9…
  - Code: hct_core.py b337bb2d…, hct_modal.py 5b8c3305…, launch.py ea2a4ca3…, odst_vendored.py f4b6c223…
  - Blend gate: work/realmlp/results/blend_gate_A_verbatim_B_bce_v2_r3_idenc.json
- Path status: dead. No test predictions and no FULL fit.

## 2026-11-25 11:00 - Claude Code (tabr) - third research round (RecSys 2023 winners + retrieval-CTR web) + 2 free CPU probes; both probes negative
- Research: two sub-agents.
  - Local RecSys 2023 ShareChat papers and code: Layer 6 1st, Intel 2nd, hahaha 3rd, AInvest 4th, Upstage.
  - Layer 6's 2017-2022 challenge papers.
  - Web: SIM / UBR4CTR / TWIN / RAT / ROK / PET, TabReD, Kaggle kNN practice.
  - Synthesis + proposals in work/tabr/RESEARCH_NOVEL.md.
- P1, entity recurrence (exact 32-d vectors, rounded to 4 decimals):
  - 434.7k distinct user vectors (3.5 rows/user), 1.14M distinct video vectors.
  - Only 0.5-0.7% of V2 rows have a user or video seen in the fit window.
  - So user-history retrieval (SIM / DIN / UBR4CTR), RIM field-match and exact-ID memory have nothing to retrieve
    at test time.
- P2, kNN correction of the 20-leg pool blend (work/tabr/blend_knn_correct.py -> results/blend_knn_correct.json):
  - Bank = V2 half 1 residuals; queries = half 2 (later in time); lambda chosen by leave-one-out on half 1.
  - Spaces: user / video / user+video emb PCA32; k 20-1000.
  - Half 2 delta -0.00003..-0.00128 in all 12 settings; pool half 2 = 0.84201.
  - Half 1 leave-one-out looked +0.00083 (user k=20): a time-local near-duplicate signal that vanishes forward in
    time.
- Train has no second label (only `watched` and the banned `request_id`), so the target-decomposition lever (AInvest)
  is N/A.
- Proposals, untested:
  - N1: label-free neighbour-feature aggregates as new XGB inputs (Intel's 2nd-place mechanism, legal form).
  - N2: class-split likelihood-ratio retrieval.
  - N3: RAT cross-sample token attention.
  - Recommendation: TabR as a leg is capped. Only N1 has a plausible blend path; it needs GPU, so it is Siddhant's
    call (pass #13 starved in-house legs after 12:00).

## 2026-11-25 11:30 - Claude Code - Dreaming pass #14 (early, Siddhant's request): entries since #13 + the in-house NN line
- Read:
  - #139 (hct-odst) and #140 (tabr research) in full.
  - The in-house NN-leg entries #125-#135 and #139, against pass #13's full-LOG verdict from 10:45.
  - Not a second end-to-end re-read one hour after #13; this pass only adds what is new since then.
- Paid off:
  - Cheap closures. hct-odst answered the one untested part of the HCT recipe for ~$0.2 in ~40 min.
  - tabr's free CPU probes closed retrieval (0.5-0.7% seen entities; kNN correction negative 12/12).
- Hours died:
  - Two GPU-only bugs in hct-odst (SWA int params, RNG device) cost 2 relaunches (~10 min, ~$0.1).
  - RealMLP total ~$2.2 on modal-acct-c for a +0.00006 blend leg.
- In-house NN ledger (ours4 Caruana weight): TabM c5 0.27, transformer 0.02, RealMLP r3 0.05, TabR 0, HCT-ODST 0,
  PairTower/DCN 0. That is five new learners on one surface since 24 Nov, best +0.00006.
- Allocation (PATHS.md notes #14):
  - Pass #13 order stands: merge top, then an external re-pull before 12:00, then fe_hunt CPU arms before 12:00.
  - realmlp marked DONE (preds on file), hct-odst DEAD, the rest STARVED.
  - Allocation only.
- Heuristics now wrong:
  - "Lower GBDT correlation = blend value" (ODST 0.976, weight 0).
  - "A recipe that jumped elsewhere will jump here" (HCT gain = metric/loss fit on small censored data).
- Lessons added: check an external recipe's gain mechanism first; CPU smoke misses CUDA-only paths (SWA, resume).
- No new concern note: pass #13's human/tasks/20261125-1045-concern-inhouse-legs-flat.md covers it, and #139 adds one more instance.
- Watermark: last pass = entry #141 (this), next due #151.

## 2026-11-25 12:20 - Claude Code (tabr) - N1: label-free neighbour-feature aggregates into the sid XGB leg (V2): solo -0.00027, blend +0.00010 base4 / +0.000067 full pool (w 0.19), KEPT
- Ask: Siddhant "Yes, run N1" (RESEARCH_NOVEL.md N1: Intel RecSys'23 2nd-place mechanism, legal form).
- Pre-check (CPU), user and video repeat timing:
  - A repeated user vector ALWAYS has the same timestamp (consecutive-repeat gap p99 = 0 h), so a "user" repeat is a
    request sibling.
  - Video repeats sit within 4 h (p99 2.6 h, span p99 3.9 h).
  - Hence every N1 neighbour search excludes bank rows within +-4 h of the query: no request-sibling information, and
    the same rule for fit, valid and test rows.
- Features (work/tabr/n1_modal.py):
  - Two fixed spaces: user-emb PCA32 and video-emb PCA32, cosine, PCA fit on a 200k fit-window sample.
  - Bank = fit rows [0, 1.15M). k = 10 / 100.
  - Per space and k: the mean over the neighbours of the top-30 gain columns of 1771ead8, plus the mean similarity.
  - 124 columns; no labels used.
  - CPU unit test vs brute force passed.
- Run: Modal modal-acct-b, L4, one container.
  - kNN 5 min per space; the first container hit the known XGB 3.0.3 cuMemCreate flake; the retry resumed from the
    kNN checkpoints.
  - Control = exact 1771ead8 V2 recipe (identical preds to the xgb leg, max |diff| 0). Spend ~$0.5.
- Result:
  - control 0.84100 (seeds .84091 / .84072, iters 525 / 376);
  - **N1 0.84073** (.84054 / .84056, iters 380 / 480): solo -0.00027, both seeds down.
  - N1 columns = 14.5% of total gain, led by n1_video_k10/k100_feature54 (0.037 / 0.033).
- Blend (work/tabr/v2arm_check.py, Caruana picked on V2 half 1, scored on half 2):
  - base4 + N1-XGB 0.841635 (+0.000098, w 0.30);
  - full legs.json pool + N1-XGB 0.842081 (+0.000067, w 0.19). First tabr-path leg with pool weight.
  - Kept under the any-positive rule. Inside single-run noise (~+-0.0001), so treat as small.
- Reading: XGB trusts the neighbour aggregates more than V2 rewards. Fit rows see neighbours on both sides in time,
  4 h+ away; valid rows only see older ones. A past-only bank for fit rows (N1b) would mirror serving exactly.
- Files:
  - out/registry/n1_xgb/ (MANIFEST; n1_va sha ebff909b029d), kNN matrices on the bruno volume.
  - Booster not saved (gap; the full fit must save it).
  - No test preds yet: a full fit needs Siddhant's OK.

## 2026-11-25 13:15 - Claude Code (tabr) - path dream pass #2 + N1 analysis (CPU, free): loss sits on novel videos; N1 replaces xgb in the pool
- Path dream pass #2: work/tabr/DREAM_PASS.md section 7. TabR-as-a-leg closed for good; the retrieval-derived-inputs
  line (N1) is the live one. Hive counter not touched (pass #13 at #138, next due #148).
- N1 analysis (work/tabr/n1_analysis.py -> results/n1_analysis.json):
  - No fit/valid informativeness skew: mean |AUC-.5| drop +0.0002; equal similarity levels.
  - Neighbour time gap: fit median 7.3 h with 54% future; valid 15.2 h with 0% future.
  - N1 - ctrl by video-similarity quintile: -0.00150 / +0.00014 / -0.00020 / +0.00030 / +0.00021.
  - By hours after the fit end: -0.00004 (0-2 h) -> -0.00042 (9-14 h).
  - 8 of 124 columns carry the gain.
  - Pool: N1 takes xgb .140 -> .017 and cb .018 -> 0.
  - Equal mean of all legs 0.841832 -> +N1 0.841866.
- Improvement plan (section 9):
  - (1) similarity gating + column pruning, XGB-only on the saved kNN matrices, ~$0.1-0.15 per arm;
  - (2) lag-matched past-only neighbours for fit rows;
  - (3) similarity-weighted aggregates;
  - (4) new spaces (user x video, frozen tabr2 key);
  - (5) N1 columns into an NN leg;
  - (6) full fit after picking the variant.

## 2026-11-25 13:55 - Claude Code (fe_hunt) - counter stress test (CPU, ~15 min, $0): feature255-286 x12 on V2 costs -0.00006 AUC; the "5.1M vs 400k" drift is a median artifact of a bimodal counter. Counters ruled out as a gap mechanism
- Ask (Siddhant): feature279 median ~5.1M on the first test night vs ~400k on train nights. Multiply feature255-286 x12
  on V2 rows, rebuild features, re-predict with the saved V2 XGB, see how far AUC drops.
- Model: saved sid XGB 6c981dcf V2 booster (out/realmlp/xgb/6c981dcf__V2_s0.ubj, sha256 2e10392601ac, 685 cols, 292 rounds,
  fit rows [0, 1.15M)). Its engineered columns (hour, emb-null flags, 49 dots, 49 latent sums) read no counter (asserted),
  so the rebuild is the identity. Counter block = 0.45% of the booster's total gain.
- Result on all 387,638 V2 rows (base 0.84068, h1 0.83990, h2 0.84073):

  | Perturbation of feature255-286 | dAUC | Spearman vs base |
  |---|---|---|
  | x12 on every row (the ask) | **-0.00006** | 0.99972 |
  | x12 on a random 13% of rows | -0.00001 | 0.99995 |
  | x3 every row | -0.00007 | 0.99974 |
  | /12 every row | +0.00002 | 0.99972 |
  | x100 every row | -0.00008 | 0.99949 |
  | feature279 alone x12 | -0.00000 | 1.00000 |
  | block shuffled across rows (info destroyed) | -0.00007 | 0.99953 |
  | block set missing | -0.00005 | 0.99916 |

  Shuffling the block costs only -0.00007, so it bounds what any rescaling can do: this XGB barely uses these counters.
- Why the premise was off (full parquet, train + test, 6h windows):
  - feature279 is BIMODAL in every window of train and test: 42-55% of rows sit at ~4.9-5.5M, the rest at 1k-400k.
    The median flips mode when the upper share crosses 50%. First test night: upper share 0.55 (median 5.1M).
    Train night windows: 0.46-0.50 (median 400k-4.9M). The first train window has median 4.93M too.
  - So the real shift is a +5-10pp mixture shift plus slow growth of the upper mode (train 4.93M -> 5.12M, test
    5.11M -> 5.53M), not a 12x scale change.
- Real extrapolation does exist, but is small:
  - 35% of test rows have at least one of the 32 counters above the train max, against 10% of V2 rows above the fit max.
  - Excess is mostly <= 8% (test max / train max 1.01-1.10; feature273 1.18, feature264 1.41).
  - Trees send everything above the last split to the same leaf, and even x100 costs -0.00008.
- Test side (full test, 1,037,090 rows): put the 468k upper-mode rows (45%) on the lower scale (/12) -> test preds
  Spearman 0.9995, mean |dlogit| 0.056. Mean pred on those rows 0.0369 raw vs 0.0359 scaled vs 0.0594 for the other rows.
  The model treats the upper mode as lower watch rate, and rescaling hardly changes that.
- Drift scan, all 584 numerics, first test night vs the same clock hours in train: 45 columns shift > 3x by median, together
  0.9% of the booster's gain (top: feature332/351/345 median -> 0, then feature273/286/270/272 = the counter block).
- Verdict:
  - Counters are NOT a mechanism for the CV->public gap on this leg. The expected loss is <= 0.0001 against a 0.005 gap.
  - Scale-free counters as the second final pick (drift hedge) are not justified. Dropping the block (fe_hunt arm 5
    "nocycle") is about neutral on V2 (missing -0.00005), so it is no hedge either.
- Not covered: Arsen's legs (own counter-rate blocks) and the NN legs. PLE / quantile / smooth-clip encoders saturate at
  the edges like trees do, so a large effect there is unlikely, but it was not measured.
- Files: work/fe_hunt/counter_stress.py; work/fe_hunt/results/counter_stress.json (sha256 833506879d49); out/fe_hunt/counter_stress.log.

## 2026-11-25 14:05 - Claude Code - Dreaming pass #15 (early, Siddhant's request): entries since #14 + unlogged work in the tree
- Read: #142 (N1), #143 (tabr path dream #2), #144 (counter stress) in full. Also checked the work tree for work without
  LOG entries: fe_hunt runs.jsonl (20 runs), work/lr_offset/, work/monotone/.
- Paid off:
  - Free CPU closures again. The counter stress test took ~15 min and $0 and removed the drift-hedge pick, which would
    have cost a retrain of several legs.
  - N1 is the first tabr-line leg with pool weight (+0.00007, w 0.19), at ~$0.5.
- Hours died:
  - The drift line has now been opened 3 times (AV/horizon 24 Nov, recency weights, counters). Each time the answer was
    "not this". The gap has no cheap fixable cause found so far.
  - fe_hunt has spent ~3h of CPU on 20 harness runs with no LOG entry. Its best arm (pr_res30, +0.0003 on the 450k
    harness) is not yet in any leg.
- Process: work/lr_offset/ and work/monotone/ have results but no claim, PATHS row or LOG entry.
- Allocation (PATHS.md notes #15):
  - merge TOP; pick 2 from legs on file (drift hedge OFF);
  - fe_hunt logs now and either reaches a GPU retrain by ~16:00 or closes;
  - N1 full fit only on merge + Siddhant;
  - drift DONE; the rest stays STARVED.
  - Allocation only.
- Heuristic now wrong: "big median shift = scale drift trees cannot extrapolate" (bimodal mixture flip).
- Lessons added: read per-window quantiles before calling drift; bound a drift hypothesis with a shuffle test.
- No new concern note: 20261124-1315 (gap) and 20261125-1045 (in-house legs flat) still describe the state; #144 only
  removes one candidate cause.
- Watermark: last pass = entry #145 (this), next due #155.

---
## 2026-11-25 15:10 - Claude Code (fe_hunt) - counter ratios + recovered denominators: XGB +0.00014 at full size, +0.00001 in the 19-model blend
- Path: fe_hunt (work/fe_hunt/, PLAN.md). Siddhant: go deep on ratio discovery, recovered denominators, velocity; keep any gain.
- Harness (harness.py): CPU XGB, fit = fixed 450k sample of [0,1.15M), valid = all V2 rows, 2 seeds per arm, keep = 2-seed mean up. v0/v1 of the harness added 19 ordinal string codes (hashed IDs) -> early stop at ~80 trees, seed noise 0.0002; results void (results/old/). Fixed: base = champion c6e2cc71's 685 cols, its params except eta .1 / 1 tree / 128 bins.
- Probe: ~26 float columns are stored ratios k/n (99% of values p/q, q<=50); n is recoverable (denom.py).
- Ratios (2-seed means, base 0.83791): top-60 by univariate gain 0.83799; residual-selected (rank corr with base in-sample residual minus best parent) 15/30/60/120/200 pairs = 0.83799 / **0.83822** / 0.83820 / 0.83803 / 0.83777; Bayesian-smoothed 60 0.83814. Kept pr_res30 (+0.00031). Strongest: 221-224 recent counters / 190-196, 215-216 window totals.
- Denominators on top of pr_res30: n+k **0.83830 (+0.00008, kept; seeds 0.83849/0.83811)**; n+k+smoothed 0.83806; smoothed only 0.83800.
- Full size (Modal modal-acct-b, 1 L4, app fe-hunt, 3.2 min, ~$0.1; base rebuilt from /vol/cache, bit-equal to local on 1000 train + 1000 test rows): fit all [0,1.15M), eta .05, ES on V2. new (767 cols) **0.84033** (h1 0.83954, h2 0.84048) vs control (685) 0.84020 (0.83943 / 0.84029): **+0.00014, both halves up.** Our merge xgb leg (forest3, eta .03, +pca) is 0.84100.
- Blend (equal prob mean, V2): S1 19 models 0.84174; +fe_new 0.84175 (+0.00001); +fe_control 0.84174; xgb->fe_new 0.84174. Test spearman S1 vs S1+fe_new 0.99998. Not submitted.
- Velocity: not run yet.
- Files: out/fe_hunt/full/{new,control}_{v2.npy,test.csv,model.json,result.json} (also on sid-sharechat:/fe_hunt/out), blend_S1_plus_fe_new.csv; work/fe_hunt/results/{runs.jsonl,blend_full_v2.json}.
- Verified by: sklearn AUC on all 387,638 V2 rows; test builder checked equal to the cache on 20k train rows.

## 2026-11-25 15:15 - Claude Code (monotone-xgb) - Monotone-constrained sid XGB on V2: solo -0.00013 (both seeds down), blend weight 0, constraint helps LESS at the 48-60h horizon on the proxy. DEAD
- Ask (Siddhant ~13:45): "Monotone-constrained XGB (one GPU run)" on the clean dose-response features (latent sums,
  feature189-252). Judge on V2 + the 48-60h horizon slice. Hypothesis: the leg differs from the bags in how it handles drift.
- Prior art: sid W4 "monotone" arm (d6ecc707, top-20 univariate + strict decile check) crashed in all 4 folds on an
  `evals` TypeError and was never logged (out/sid/xgb_results/CV/d6ecc707__*.json). So this is the first real run.
- Directions (CPU, work/monotone/directions.py, V2 fit rows [0, 1.15M) only): 20 quantile bins, Spearman(bin, watch rate).
  Constrain only if |rho| >= 0.9 on the whole window AND on both halves, same sign.
  - 29 of 113 pass: 25 of 49 latent sums (19 +, 6 -), and 4 of 64 counters: feature214/221/222/223 (+).
  - Most of feature189-252 sit at |rho| 0.5-0.85 or move between halves. The brief's "up to 0.97" holds for a few only.
- GPU run (work/monotone/mono_modal.py): exactly the 1771ead8 V2 recipe of the N1 control (n1_base_cfg.json), plus
  `monotone_constraints` on those 29. Modal modal-acct-b, 1 L4, 14:25-14:38, ~$0.2. Seeds 0/1 in sequence,
  checkpointed per seed. Control not re-run (/tabr2/n1/V2/ctrl_va.npy = xgb leg, 0.84100).
- Result (V2, all 387,638 rows):

  | | seed 0 | seed 1 | 2-seed | iters |
  |---|---|---|---|---|
  | control | 0.84091 | 0.84072 | **0.84100** | 525 / 376 |
  | monotone | 0.84071 | 0.84070 | **0.84087 (-0.00013)** | 392 / 485 |

  - The 29 constrained features hold 29-35% of gain, close to the control (31.5% in its top 40). The top features did
    not change.
  - Corr with control: 0.9987 (logit).
- Blend (work/monotone/blend_check.py; Caruana picked on V2 half 1, scored on half 2; self-test with ctrl-as-mono = 0.00000):
  - base4 + mono: +0.000000, w 0.
  - mono replaces xgb in base4: -0.000005.
  - full legs.json pool + mono: +0.000000, w 0.
  - mono replaces xgb in the pool: -0.000022.
  - **Not kept** (no positive gain anywhere).
- Slices of the solo delta (mono - ctrl):
  - Hours after the fit end: [0,3) -0.00061; [3,6) -0.00017; [6,9) -0.00005; [9,14) +0.00009. V2 half 2 +0.00008.
    The deficit shrinks with horizon inside V2.
  - Rows with >= 1 constrained feature in a 0.5% fit tail (17.5% of rows): -0.00026. Rows inside: -0.00009.
    The tails, where the constraint should help, lose most.
- Does it extrapolate at all? (work/monotone/test_range.py)
  - Only 0.005% of V2 rows and 0.029% of test-sample rows leave the train range on any constrained feature.
  - The 0.5% tail share is the same in V2 and test (17.5% / 17.7%).
  - The latent sums are a frozen recommender's logits and do not drift. A tree already sends out-of-range values to
    the edge leaf, so here the constraint can only reshape the response inside the range.
- 48-60h horizon (CPU proxy, work/monotone/horizon.py; design of drift/decay.py):
  - Target = train hours [60,72) (359k rows, all V2 valid). Proxy fit on 150k rows of a 12h window, fixed 400 rounds,
    eta .1, depth 8, no early stopping; features = drift proxy + the 49 latent sums.
  - Directions are re-derived on each proxy's own window, so the far proxy gets no future knowledge: 10 / 9 latent sums
    pass, no counter passes.

  | proxy window | horizon | unconstrained s0 / s1 | monotone s0 / s1 | mean delta |
  |---|---|---|---|---|
  | [48,60h) | 0-12h | 0.81867 / 0.81881 | 0.81946 / 0.82009 | +0.00103 |
  | [0,12h) | 48-60h | 0.81881 / 0.81721 | 0.81922 / 0.81802 | +0.00061 |

  - The constraint helps the over-fit proxy less at 48-60h than at 0-12h, the opposite of the hypothesis.
  - The proxy gain is regularisation of a 150k-row, no-early-stopping model. It does not survive the early-stopped
    1.15M-row recipe (-0.00013).
  - Unconstrained proxy decay 0-12h -> 48-60h = -0.00073 on the mean; the seed spread at 48-60h is 0.0016.
- Verdict: DEAD as a leg and as a drift hedge. One run, no follow-up arms proposed. Booster saved.
- Files:
  - out/registry/mono_xgb/ (MANIFEST; mono_va.npy sha256 e1eb8be20438; boosters mono_s0/s1.ubj);
  - sid-sharechat:/mono/V2/;
  - work/monotone/results/ (directions 46a4560ed8cb, horizon 3fbe6fc3e44d, blend_check fed15071110e,
    test_range 031e56c426d8).
- Verified by: sklearn roc_auc_score on all V2 rows; control preds identical to the xgb leg; blend checker self-test exact 0.

## 2026-11-25 15:30 - Claude Code - Dreaming pass #16 (early, Siddhant's request): entries since #15 + unlogged GPU arms
- Read: #146 (fe_hunt ratios + denominators) and #147 (monotone-xgb) in full. Also read the unlogged outputs on the
  bruno volume: N1 fix batch (tabr-n1, 13:55-14:21), work/tabr/results/n2_probe.json, and work/lr_offset/ (claimed, not run).
- The XGB-recipe variant series since 12:00 (all on the 1771ead8 V2 surface; V2 control 0.84100; blend = Caruana pool on
  V2 half 2):

  | variant | solo V2 | blend | spend | logged |
  |---|---|---|---|---|
  | N1 neighbour aggregates | 0.84073 | +0.00007 (w .19) | ~$0.5 | #142 |
  | N1 gate / prune / gate_prune | 0.84090 / 0.84075 / 0.84097 | not run | ~$0.3 | **no** |
  | fe_hunt ratios + denominators (own base) | +0.00014 vs own control | +0.00001 (19-model eq mean) | ~$0.1 + ~3h CPU | #146 |
  | monotone constraints | 0.84087 | 0 (w 0) | ~$0.2 | #147 |
  | N2 probe (te/aff) | n/a | +0.00006 pool | $0 | **no** |
  | lr-offset | pending | | ~$0.35 | claimed |

  None of these moves V2 or the blend beyond single-run noise (seed spread ~0.0002). That is five variants in 3.5 h.
- Paid off:
  - Cheap closures again. The monotone leg took one ~$0.2 run, and the free CPU checks (range share, horizon proxy)
    explained why it fails.
  - fe_hunt finally logged, with a full-size check.
- Hours died:
  - ~3h of fe_hunt CPU for +0.00001 in the blend.
  - The GPU queue on bruno: three sessions targeted one L4 within 30 min. lr-offset's spawn sat pending behind tabr-n1
    and then behind mono. One GPU at a time held, but only because the pending call never got a container.
- Allocation (PATHS.md notes #16). Deadline 23:59, ~8.5h left:
  1. merge: TOP; final picks from the legs on file.
  2. lr-offset: run it now (claimed, GPU free, last in the queue), then log it.
  3. Further XGB-surface variants: STARVED unless Siddhant asks.
  4. fe_hunt: CLOSED as history (pass #15's 16:00 bar: blend +0.00001).
  5. monotone-xgb: DEAD.
  6. tabr N1: owner logs the fix-batch arms + n2 probe; full fit only via merge + Siddhant.
  - Allocation only.
- Heuristics now wrong:
  - "A clean marginal dose-response makes a monotone constraint safe": it lost most in the fit tails, where it binds
    (-0.00026 there vs -0.00009 inside).
  - "Monotone constraints let trees extrapolate under drift": trees already extrapolate flat, and only 0.029% of test
    rows leave the train range on these features.
- Lessons added: (1) regularisers look good on proxies with no early stopping and give it back on the real recipe;
  (2) measure the out-of-range share in test before building an extrapolation fix for trees.
- Concern note: human/tasks/20261125-1530-concern-xgb-variant-polish-loop.md.
- Watermark: last pass = entry #148 (this), next due #158.

## 2026-11-25 15:20 - Claude Code (tabr) - N1 fix batch (gate / prune) + label-aware probe: fixes raise solo, LOWER blend gain; original N1 stays the blend pick
- Ask: Siddhant ("fix this for now"). XGB-only arms on the saved kNN matrices.
  - Modal modal-acct-b, L4, one container, ~$0.4. Boosters saved ({arm}_s{0,1}.ubj on the volume).
  - gate: aggregates -> NaN where that space's k10 sim < its fit-window q20. Gated rows: fit 20%, valid user 19% /
    video 28%.
  - prune: keep the 8 used columns + 4 sim columns. Correction to 13:15: those 8 carried 64% of N1's gain
    (0.093 / 0.145), not all of it.
- V2 (2 seeds, ES on V2 like the xgb leg; control 0.84100):

| arm | solo | pool Caruana d (w) | base4 d (w) | equal-prob mean of 22 legs d (all V2 / 9-14 h rows) |
|---|---|---|---|---|
| N1 original | 0.84073 | **+0.000067** (.19) | +0.000098 (.30) | **+0.000035** / +0.000030 |
| prune | 0.84075 | +0.000011 (.02) | +0.000090 (.15) | +0.000027 / +0.000031 |
| gate | 0.84090 | +0.000018 (.19) | +0.000045 (.34) | +0.000028 / +0.000019 |
| gate_prune | **0.84097** | +0.000025 (.14) | +0.000057 (.33) | +0.000025 / +0.000021 |

- Reading:
  - Gating recovers most of the solo loss (the novel-video segment).
  - But it makes N1 more like plain XGB, so blend gains shrink.
  - All arms are positive in every blend scheme, including the late-horizon rows; differences between arms are
    inside noise.
  - Blend pick = N1 original (best in both Caruana and equal mean).
- Label-aware probe (work/tabr/n2_probe.py -> results/n2_probe.json; 60k V2 rows; past-only train bank, +-4 h
  excluded; logistic on [base logit, signal], fit on half 1, scored on half 2):
  - Univariate: content-similarity TE (video k200) 0.711; audience affinity (video) 0.629 / (user) 0.635.
  - Increment over ctrl XGB / N1 / pool: TE +0.00000 / +0.00000 / +0.00000.
  - Affinity +0.00002 / +0.00005 / +0.00006: small but positive on all three bases.
- Deviation probe (own value - neighbour mean, linear over ctrl): -0.00006..+0.00001, dead.
  - Video neighbours are near-copies: neighbour-mean AUC = own AUC for feature54 / 418 / 53.
- Files: out/registry/n1_xgb/v2/ (+ arms); out/tabr/screen/N1_*/.

---
## 2026-11-25 15:40 - Claude Code - Dreaming pass #17 (early, Siddhant's request: "log everything and RUN DREAM PASS")
- Read: #149 (tabr N1 fix batch) in full; passes #13-#16 for the day's allocation; the fe_hunt session behind #146 end
  to end (harness v0/v1 void runs in work/fe_hunt/results/old/, 22 corrected runs, Modal full run).
- Paid off:
  - Reusing the volume cache: the full-size check ran in 3.2 GPU minutes (~$0.1) after a ~1h local CPU build. Only the
    82 new columns were uploaded (3.6 min), and the base was rebuilt on Modal and checked bit-equal to local rows.
  - Residual-ranked feature selection (4x the univariate pick on the same budget).
- Hours died:
  - fe_hunt harness v0/v1: ~1h of CPU and 6 runs voided by ID codes the champion never had.
  - Local full CPU build: OOM once (other sessions held ~14 GB RAM), rewritten to stream in chunks (~25 min).
  - Modal launch: a Windows console encoding error and a max_bin mismatch cost 2 relaunches (~15 min).
  - Net: ~4.5h of fe_hunt for +0.00001 in the blend.
- Allocation (PATHS.md notes #17): merge TOP with today's 5 unused submissions and the 2 final picks; lr-offset finish
  and log; fe_hunt CLOSED (velocity never run); N1 DONE as a candidate; everything else STARVED. Allocation only.
- Heuristics now wrong: "same rows + seeds is enough for a fair screen" (column and stopping parity too);
  "univariate gain over parents ranks ratios".
- Lessons added: harness parity check (best iteration + seed spread vs the real leg); residual-ranked feature selection;
  one-leg gains dilute ~1/19 in the equal mean.
- No new concern note: 20261125-1530 (XGB-variant polish loop) covers it. New fact for the human: 0 of today's 5
  submissions used at 15:40, ~8h to the deadline.
- Watermark: last pass = entry #150 (this), next due #160.

## 2026-11-25 15:25 - Claude Code (lr-offset) - sid XGB boosted from the recommender's LR logit (base_margin) on V2: solo -0.00194 (both seeds), loses in every offset decile and every horizon slice; blend +0.00002 pool (w .02). DEAD
- Ask (Siddhant ~13:30, one GPU run): LR on the 49 user x video embedding dots + 14 bias scalars (feature33-39,
  47-53) -> its logit as XGB `base_margin`, so the trees learn only a correction on top of the pretrained recommender.
  - Premise: the stacked linear score as a FEATURE (linemb, LOG 24 Nov 15:30) lost -0.00013 and took 32% of the gain;
    as an offset the trees cannot split on it. The dots do not drift, so the leg should hold out of time.
- LR (fit rows [0, 1.15M) only; 63 weights on 1.15M rows, so in-sample fit logits ~ out-of-sample, no OOB needed):
  - V2 AUC **0.81096** (fit 0.80936); dots alone 0.72868. Calibrated: V2 mean pred 0.0497 vs rate 0.0489.
  - Same on Modal and local (max |logit diff| 0.005).
- Mechanics check (CPU, work/lr_offset/smoke_local.py): with base_margin set, XGB 3.0.3 does NOT add base_score.
  Margin with offset - margin without - s = 2.913 = -logit(base_score 0.0515) on every row. So pred = sigmoid(s + trees).
- XGB = exactly the 1771ead8 V2 recipe (work/tabr/n1_base_cfg.json), offset the only change. Control = registry xgb
  leg (0.84100), not re-run.
  - Modal modal-acct-b, 1 L4, work/lr_offset/lr_offset_modal.py.
  - Spend ~$0.35 (~13 L4-min incl. the cancelled first call).
- Result (all 387,638 V2 rows):
  | | seed 0 | seed 1 | 2-seed | iters |
  |---|---|---|---|---|
  | control | 0.84091 | 0.84072 | **0.84100** | 525 / 376 |
  | lr-offset | 0.83877 | 0.83883 | **0.83906 (-0.00194)** | 836 / 872 |
  - Trees-only part AUC 0.705; offset alone 0.811. Logit corr with control 0.987.
  - Gain moved off the embedding columns: latent_u4_v6 21.3% -> 1.4% of gain; feature54 is now top (5.4%).
- Where it loses (lrm - ctrl AUC):
  - Inside every offset decile: -0.0019 .. -0.0097. So it ranks rows worse WITHIN a given LR level, not only across.
  - Every horizon slice: 0-2 h -0.00226, 2-4 h -0.00291, 4-6 h -0.00148, 6-9 h -0.00098, 9-14 h -0.00214. Non-drifting
    inputs did not protect it out of time.
- Why (CPU diagnostics, work/lr_offset/diag.py):
  - The LR adds no information: LR on [control logit, s] on V2 half 1 gives s weight -0.025; half 2 -0.00002.
  - The control already uses that direction, steeper and nonlinear: slope of control logit on s = 1.21 (corr 0.84).
  - The offset trees ADD +0.37 s more (corr 0.41), so they rebuild the direction, they do not cancel it.
  - Reading (not proven): the trees must model f - s, where s is an oblique linear sum over 63 columns. Axis-aligned
    splits approximate that with staircases: ~65% more trees and ranking noise at every s level.
- Blend (work/lr_offset/blend_check.py; Caruana picked on V2 half 1, scored on half 2):
  - base4 + lrm +0.000033 (w .09); lrm replaces xgb in base4 -0.000164.
  - full legs.json pool + lrm +0.000016 (w .02); lrm replaces xgb in the pool -0.000004.
  - Equal-mean / logistic on [ctrl, lrm] half 2: +0.00008 (lrm coef 0.16).
- Verdict: DEAD as a leg. It is 0.002 weaker solo. Its +0.000016 pool gain is decorrelation from a weaker model, and
  it is below noise (~0.0001). It would also need a ~$0.5 full fit. Strength-over-decorrelation rule (Siddhant 24 Nov) ->
  not kept. Siddhant can override under the any-positive rule.
- Process breach (correcting pass #16): the first spawn (14:19) DID get a container at 14:33, after I had checked
  `modal container list` (empty). It overlapped mono-xgb (14:25-14:38) for ~2 min: LR fit + matrix build, then I cancelled
  it at 14:35. The relaunch waited (launch_when_idle.sh) until every profile was idle (14:41). It then queued ~16 min for
  an L4 and ran 14:57-15:07. Lesson: a pending spawn is a running job; cancel it, or count it, before anyone else launches.
- Files:
  - out/registry/lr_offset/v2/:
    - lrm_va.npy sha256 9752e56e170d; s0/s1_va.npy f25b38455733 / 87c1730e174b;
    - boosters s0.ubj e85b307d2bde / s1.ubj 81484cc60325 (predict needs base_margin = LR logit);
    - lr.npz 0acae9e26d5d (coef, stats, logits for all train rows).
  - sid-sharechat:/lr_offset/V2/.
  - work/lr_offset/: lr_offset_modal.py 1b016d4279bb, blend_check.py 7c72c8c327df, diag.py b0cd460fb93e,
    results/ (blend_check.json ae0a83e4b514, diag.json 0fcabf8336d3, lr_local.json, smoke_local.json, diag_stack.json).
- Verified by: sklearn roc_auc_score on all V2 rows. Control = registry xgb V2 preds (= N1 ctrl, bit-identical).
  Offset semantics checked on CPU (above).

## 2026-11-25 16:05 - Claude Code (tabr) - path dream pass #3 + retrieval-theory analysis (CPU, free): every label channel of retrieval is <= 0 forward in time; tabr research closed; P1 corrected
- **CORRECTION** to LOG 11:00 / RESEARCH_NOVEL P1 ("users / videos ~99% new"):
  - The exact-hash of rounded float vectors was wrong.
  - By ID code: item (feature18) 89%, author (feature23) 95%, user (feature5) 5.6% of V2 rows were seen in the fit
    window.
  - Items: 20.5 rows / item, repeat gap p50 0.18 h. Authors: top author = 44% of rows.
  - Video-space kNN neighbours are 81% same-item rows (same-item cosine 0.9998). The n2 "content TE" was in effect an
    item TE.
- n3 probe (work/tabr/n3_probe.py -> results/n3_probe.json):
  - Setup: all 387,638 V2 rows; exact item / author; fit-window history.
  - Method: logistic on [base logit, set], fit on V2 half 1, scored on half 2.
  - Increments over ctrl XGB / N1 / pool:
    - TE -0.00007 / -0.00006 / -0.00006;
    - trend (recent-6 h vs long-run, momentum, gap) -0.00014 / -0.00011 / -0.00016;
    - audience affinity -0.00002 / -0.00003 / -0.00002;
    - all -0.00028 / -0.00024 / -0.00027.
  - Univariate: item TE 0.700, author TE 0.615, item trend 0.591, affinity 0.58 / 0.62.
- Theory summary (work/tabr/DREAM_PASS.md section 10):
  - kernel-regression channels (entity memory / local structure / drift) are all measured <= 0;
  - learned-metric collapse explains corr 0.98-0.996;
  - rare-positive SNR (~2.5 positives in k = 50) explains the near-uniform attention;
  - N1's blend weight is feature-smoothing diversity that replaces xgb.
- Allocation: tabr / retrieval research CLOSED. The remaining tabr-path value = an N1 full fit for tonight
  (Siddhant's call).

## 2026-11-25 15:35 - Claude Code - Dreaming pass #18 (early, Siddhant's request): #151 lr-offset + every offset / residual attempt in the LOG
- Read: #151 in full; passes #15-#17; every LOG entry that boosts or trains on top of another model's logit
  (grep offset / residual / base_margin / stack, 23 Nov - today).
- Offset / residual ledger (5 attempts):
  | when | learner on top | offset from | result |
  |---|---|---|---|
  | 24 Nov 03:30 | XGB, 9 trees | transformer logit (different model, ~0.838) | +0.00009 (+0.00021 on 2 seeds) |
  | 24 Nov 15:30 | bilinear residual | exact LR on dots + raw dims | -0.00481 |
  | 25 Nov 00:05 | LightGBM 4 leaves | Caruana blend logit | +0.00000 |
  | 25 Nov 10:15 | TabR NN | XGB logit | collapses to the offset, -0.00361 |
  | 25 Nov 15:25 | XGB, full recipe | LR on 63 of XGB's own inputs (0.811) | -0.00194 |
  - The one positive: the offset came from a strong model built on different inputs. Every offset built from the
    learner's own inputs, or a learner given a much stronger offset, lost or did nothing.
- Paid off: the mechanics smoke (CPU, minutes) pinned the base_score semantics before the GPU run. Diagnostics after the
  run explained the loss for $0.
- Hours died:
  - ~45 min of wall clock waiting on the bruno L4 (two pending spawns, ~14 + ~16 min queue).
  - One stacking check costs seconds: LR on [control logit, s] on V2 half 1 gives s weight -0.025. Run before the GPU job,
    it would have shown the offset adds no information. It would not have predicted the size of the loss.
- XGB-surface series since 12:00 is now 6 variants (N1, N1 fixes, fe_hunt, monotone, N2 probe, lr-offset). Best blend
  gain +0.00007 (N1). No new concern note: 20261125-1530 covers it; its lr-offset line is now filled in.
- Allocation (PATHS.md notes #18): lr-offset DEAD; XGB-surface variants CLOSED (no queue); merge TOP (5 unused slots,
  2 final picks); everything else unchanged from #17. Allocation only.
- Heuristics now wrong:
  - "An offset avoids the stacking trap": the trap got worse. A feature can be ignored by the trees (-0.00013); an
    offset cannot be ignored (-0.00194).
  - "Inputs that do not drift make a leg hold out of time": the loss was the same at 0-2 h and 9-14 h.
  - Pass #16: "one GPU at a time held because the pending call never got a container". It did get one; ~2 min overlap.
- Lessons added: (1) offset from the learner's own inputs; free stack check first; (2) a pending Modal spawn is a running job.
- Watermark: last pass = entry #153 (this), next due #163.

## 2026-11-25 16:10 - Claude Code (tabr) - deep research round 4 (4 researchers + report): TabR capped as a leg; under EQUAL weights both TabR legs slightly hurt; best move = drop tabr2, add N1
- Report: work/tabr/reports/TabR score improvement routes.md. Notes: work/tabr/research_notes/TabR score improvement routes/
  (inventory_and_eqmean, retrieval_icl_advances, ctr_timesplit_training, equal_weight_ensembling).
- New CPU measurement (work/tabr/eqmean_check.py -> results/eqmean_check.json): equal PROBABILITY mean, the shipped
  form (Caruana banned, Siddhant 16:10).
  - sub19 = the public-best composition, V2 0.841745.
  - Deltas, all V2 / h2 (blocks > 0 of 8):
    - remove tabr2 +0.000032 / +0.000022 (7/8); add tabr2 twice -0.000038 (0/8);
    - add B2 / B3 / B4 / C23 -0.000026..-0.000045 (0-1/8);
    - add N1 +0.000027 (7/8); swap N1 for xgb +0.000016;
    - remove tabr2 + add N1 +0.000058 / +0.000044.
  - In the 22-leg pool, removing merge-2 `tabr` gives +0.000058 (7/8); removing both TabR legs gives +0.000082 (8/8).
- External evidence:
  - TabReD: TabR is the method hurt most by time splits (-2.78% vs MLP).
  - The best untried levers (seeds 2 -> 5, Muon, XGB -> TabR distillation) have centre estimates of +0.0003..+0.0005
    solo, which is about 0 in the equal mean; none fits the deadline.
  - Distillation of train-row OOF teacher preds is not the banned request_id form (flagged for Siddhant).
- Messaged the merge session: TabR legs hurt the equal mean; never ship merge-2 `tabr`.
- The N1 FULL fit was launched by the merge session at 15:42 from tabr-n1.run_full (Siddhant's approval given there).
  It is the only GPU job running. Test-row kNN in float64 with a batch-independence assert.

---
## 2026-11-25 16:10 - Claude Code (merge) - Plan: N1 full fit (running) + tabr2 -> N1 swap in every blend; family-equal blends; no submissions by agents
- Siddhant (15:55-16:05): no agent submissions ("i will make all submissions"); run N1's full fit here; use our models AND Arsen's,
  everything, even if V2 is a bit lower; "drop tabr and replace with n1".
- N1 full fit: launched here at 15:42 on the TabR session's deployed tabr-n1.run_full (work/tabr/n1_modal.py, CFG
  n1_base_cfg.json): original N1 (1771ead8 + 124 label-free neighbour aggregates), ALL train rows, 500 rounds, seeds 0/1,
  bank = all train with the +-4h rule, float64 test search + batch-independence assert. Modal modal-acct-b, 1 L4, the only
  GPU job (checked 3 profiles), ~$0.6. TabR session told not to launch a duplicate (acked 15:49).
- Blend plan (work/merge/everything.py; runs automatically when /vol/tabr2/n1/FULL/n1.csv lands; files out/merge/queue_d3/):
  E0 S1 with tabr2 -> n1 (19); E1 all models except tabr2, equal (20: ours 4 + fe_new + Arsen v2 5 + v1 8 + realmlp + n1);
  E2 0.5 v1 (his weights) + 0.5 rest; E3 0.8 v1 + 0.2 n1; F3/F5 family-equal with n1 in place of tabr2.
- V2 preview (n1 V2 preds already on file; all 387,638 V2 rows): S1 0.84174 -> swap 0.84180 (+0.00006, both halves up);
  E1 0.84181; F3 0.84181; F5 0.84174. TabR session's eq-mean check agrees on sign (tabr legs -2e-5..-8e-5, N1 +3e-5).
- Family blends with tabr2 (built before the swap; work/merge/results/family_blends.json): F3 0.84174 (test Spearman vs S1
  0.99999 = same submission), F5 0.84148 (0.99962). Kept for reference only.
- Day-3 v1-centred files P1-P5 (work/merge/results/day3_proposals.json) on file. Kaggle: 0/5 used today at 16:10.

## 2026-11-25 16:20 - Claude Code (tabr) - N1b coded (not run): past-only neighbours for every query + neighbour age + growth columns; evidence from free probes
- Probes (CPU, free):
  - feature54 is constant within an item (likely video length). feature418 / 53 / 430 / 515 vary within items
    (within-item SD 12-26% of total; feature53 corr with time +0.14).
  - (nbr k10 mean - own) is more predictive on valid rows (|AUC-.5| .03-.06) than on fit rows (.01-.02): fit-row
    neighbours are 54% future, so the past / future deltas cancel.
  - Mean shift of (nbr - own), valid vs fit: -0.02..-0.04 SD, growing to 5-9 h. Train/serve skew of N1's inputs.
- N1b (work/tabr/n1_modal.py run_n1b; CPU unit test vs brute force passed):
  - Every query sees only bank rows older than t - 4 h (the serving condition); < 200 past rows -> NaN.
  - Adds neighbour age (k10, hours). Arm n1b_grow adds own - nbr for feature418 / 53 / 430 / 515.
  - Estimate: equal-mean -0.00001..+0.00008 (centre ~+0.00004); main value = robustness on the 0-78 h test horizon,
    which V2 cannot measure.
  - Not launched (Siddhant: later). Needs a deploy once the N1 full fit finishes.

## 2026-11-25 16:40 - Claude Code (tabr) - N1 FULL fit done (launched by the merge session, Siddhant's OK there): test csv verified
- Run: tabr-n1.run_full on bruno (one L4), 15:42-16:35 IST, 52.5 min (~$0.7).
  - Bank = all train rows, +-4 h rule; test-row kNN in float64; 2 seeds x 500 rounds (x1.155 of the V2 best iterations,
    the same rule as xgb_1771ead8_full).
- Checks:
  - 1,037,090 rows; ids == sample_submission; finite; range 7.5e-05..0.652; mean 0.04876.
  - Batch-independence max|diff| 0.0 (user and video spaces); seed corr 0.996.
  - Test logit corr: xgb 0.9953 (V2 0.9965), nn 0.984, tabr2 0.978, cb 0.978.
- Files: out/registry/n1_xgb/full/ (n1.csv sha256 49b25749180c, boosters, per-seed preds; MANIFEST). Volume
  /tabr2/n1/FULL/.
- Caveat sent to merge: N1's solo deficit grows with horizon on V2 (-0.00004 at 0-2 h -> -0.00042 at 9-14 h); test
  runs 0-78 h. The safe pick stays 1_all_eq; sub19 - tabr2 (+0.000032 V2) carries no horizon risk.

## 2026-11-25 16:55 - Claude Code (merge) - Class-weighted full-fit ensemble with N1: K1_class_n1.csv ready for Siddhant (NOT submitted)
- Ask (Siddhant ~16:45): best ensemble, family/class weighting, N1 in it, every member a full fit.
- Members (19, all refit on all 1,537,638 train rows): ours xgb / cb / nn / tf (LOG 2026-11-24 12:35), N1 (sha 49b25749180c, LOG 16:40), RealMLP full, Arsen v2 5 + Arsen v1 8 full refits (LOG 02:20 / 04:45).
  Excluded: tabr2 (Siddhant 16:05 swap to N1); fe_new (its test preds come from a fit on [0,1.15M) only, not a full fit).
- Fixed-rule schemes (work/merge/family_class.py -> results/family_class.json; V2 for reference only, no search):

| scheme | V2 | h1 | h2 | test sp vs eq19 | GBDT share | N1 w |
|---|---|---|---|---|---|---|
| eq19 (equal, tabr2 -> n1) | 0.84180 | 0.84086 | 0.84203 | 1 | .421 | .053 |
| **K1 class 50/50 GBDT vs NN, equal inside** | **0.84180** | 0.84088 | 0.84201 | 0.99997 | .500 | .0625 |
| K2 class 50/50, then pipeline family, then equal | 0.84179 | 0.84085 | 0.84201 | 0.99994 | .500 | .056 |
| F3 pipeline family 1/3 each | 0.84180 | 0.84085 | 0.84204 | 0.99999 | .425 | .056 |
| K3 pipeline family, then class 50/50 | 0.84179 | 0.84085 | 0.84201 | 0.99994 | .500 | .056 |

- Pick: K1. Weights: 8 GBDT (xgb, cb, n1, d3_101, lgb31ord, corrected_d5, corrected_d8, corrected_cat) 0.0625 each; 11 NN (nn, tf, realmlp, mini101, miniraw101, minitop250, tabm_ple, tabm_ple32, tabm_rawple, tabm_raw42, tabm_raw48) 0.04545 each. Probability mean.
- File: out/merge/queue_d3/K1_class_n1.csv, sha256 2c0280c96597; 1,037,090 rows; ids == sample_submission; finite, range 4.7e-05..0.628, mean 0.0488. Test Spearman vs public-best 1_all_eq (0.83529) 0.99989.
- Read: every scheme sits within 0.00001 V2 of the others; the weighting choice is not measurable here. Expected public vs 0.83529: about +0.00005 (the tabr2 -> N1 swap), inside noise. N1 caveat stands (solo deficit grows with horizon).

## 2026-11-25 17:10 - Claude Code (merge) - K1_class_n1 public 0.83526 (-0.00003 vs best); H_ours50_arsen50.csv built for Siddhant (NOT submitted)
- K1_class_n1.csv (sha 2c0280c96597, LOG 16:55) submitted by Siddhant: **public 0.83526** vs best 0.83529 (1_all_eq). Inside noise; best unchanged.
- Read: all four 19-model fixed-weight blends so far land 0.83525-0.83529 public (1_all_eq .83529, 2_arsen .83526, 3_half .83525, K1 .83526); test Spearman between them >= 0.9998. Re-weighting the same 19 full-fit models does not move public; the blend is saturated on this model set.
- Siddhant 17:05: one more, 50% ours / 50% Arsen. H_ours50_arsen50 (work/merge/family_class.py): ours 6 (xgb, cb, n1, nn, tf, realmlp) 0.0833 each; Arsen 13 (v2 5 + v1 8) 0.0385 each. Probability mean.
  - V2 0.84177 (h1 0.84082, h2 0.84201), reference only. Test Spearman: vs 1_all_eq 0.99989, vs 3_half 0.99983, vs K1 0.99994.
  - File: out/merge/queue_d3/H_ours50_arsen50.csv, sha256 59ccb7c74cbe; 1,037,090 rows; ids == sample_submission; finite, range 5.1e-05..0.625, mean 0.0490.
  - Nearest prior: 3_half (.5 c9504da4 Caruana blend of our 4 + .5 Arsen 13) = 0.83525. Differences: ours side now 6 models equal (adds n1, realmlp), no Caruana.

## 2026-11-25 17:20 - Claude Code (tabr) - deep research round 5 (N1b): past-only + horizon-matched neighbours, drop age / growth columns, NaN-as-0 bug; free pseudo-horizon check proposed
- Report: work/tabr/reports/N1b neighbour feature improvements.md. Notes: work/tabr/research_notes/N1b neighbour feature
  improvements/ (neighbour_feature_theory, point_in_time_theory, item_dynamics_coldstart, dataset_diagnostics).
- New CPU diagnostics (work/tabr/n1b_diag.py -> results/n1b_diag.json):
  - Noise null for the logistic probe: k pure-noise columns cost -0.00001 (k=1) / -0.00025 (31) / -0.00105 (121).
    So earlier "<= 0" probe verdicts are partly the noise floor. The n3 trend set (-0.00014 at k=5) is ~-7 SD:
    actively unstable over time.
  - 227 / 584 columns move within items. The strong item columns (408-431) are 76-98% static.
  - Exact-item growth: dlast / rate forms flip sign in 19-20 / 60 columns between late-fit and V2 (skew). The dmean
    form is stable (2 / 60) but at most +0.00005.
  - Age / time-since columns shift +1.0..+1.6 SD late-fit -> V2 and duplicate in-row counters: dropped.
- Design recommended:
  - Arm A: past-only neighbours for train rows (t - 4 h).
  - Arm B: horizon-matched L ~ U(4 h, 72 h) per train row (train span only; shaping L from test timestamps flagged as a
    possible test statistic).
  - Both: N1's 124 columns unchanged, NaN-aware means (bug: nan_to_num(0).mean in n1_modal.py; 0.64% of rows'
    user-space latent means are exactly 0).
- Validation: pseudo-horizon fold. Fixed boosters; V2 rows' neighbour features rebuilt with the bank cut at fit_end - L
  (L = 0 / 12 / 24 / 36 h); gate = equal-mean delta >= 0 at L = 24 / 36.
  - Step 0 = run it on the shipped N1 (via the saved prune boosters) to decide whether N1 belongs in tonight's blend.

## 2026-11-25 17:20 - Claude Code (merge) - H2_ours50_arsen50_tabr2.csv: the 50/50 file with tabr2 back in the ours half (NOT submitted)
- Siddhant 17:20: add tabr2 back into the 50/50 file. tabr2 = full fit on all train rows (2 seeds, epoch 5; out/merge/test/tabr2.csv sha256 d0a11adae6aa), V2 solo 0.83932.
- Weights: ours 7 (xgb, cb, n1, nn, tf, realmlp, tabr2) 0.0714 each = 50%; Arsen 13 (v2 5 + v1 8) 0.0385 each = 50%. Probability mean (work/merge/family_class.py).
- V2 0.84173 (h1 0.84077, h2 0.84198), reference only: -0.00004 vs H_ours50_arsen50 (0.84177), the same sign as the tabr path's equal-mean check (tabr2 -0.00003).
- Test Spearman: vs 1_all_eq (public .83529) 0.99993, vs 3_half (.83525) 0.99979, vs H_ours50_arsen50 0.99996.
- File: out/merge/queue_d3/H2_ours50_arsen50_tabr2.csv, sha256 c9704cc40903; 1,037,090 rows; ids == sample_submission; finite, range 5.9e-05..0.615, mean 0.0490.

## 2026-11-25 17:35 - Claude Code (merge) - Siddhant: last 2 submissions held for N1b + untried research ideas; tabr2 stays dropped
- Siddhant ~17:30: the last 2 submissions are built only after BOTH N1b and the untried deep-research ideas (HANDOVER-20261125-1610 #1-7) are done. Note: human/notes/20261125-1730-siddhant-last-two-subs-hold.md; STATUS + board updated.
- Siddhant ~17:35: "tabR definitely needs to stay dropped cause it does -0.00001" (his read of the H2 50/50-with-tabr2 result; exact public score not given in chat). Agrees with V2: tabr2 -0.00004 in the 50/50 (0.84177 -> 0.84173), -0.00003 in the equal mean. No TabR leg in the final 2 files.

## 2026-11-25 17:40 - Claude Code (merge) - Public: H_ours50_arsen50 0.83527, H2 (+tabr2) 0.83526; 2 submissions left, held
- Siddhant submitted both 50/50 files (Kaggle screenshot, 17:40):

| file | sha256 | V2 | public |
|---|---|---|---|
| H_ours50_arsen50 (ours 6 / Arsen 13, 50/50) | 59ccb7c74cbe | 0.84177 | **0.83527** |
| H2_ours50_arsen50_tabr2 (ours 7 incl. tabr2) | c9704cc40903 | 0.84173 | 0.83526 |
| K1_class_n1 (GBDT/NN 50/50) | 2c0280c96597 | 0.84180 | 0.83526 |

- Read: tabr2 = -0.00001 public, -0.00004 V2: stays dropped. All 7 fixed-weight blends of these models sit at 0.83525-0.83529 public; best unchanged (1_all_eq 0.83529). Weighting is exhausted on this model set.
- Kaggle today: 3 of 5 used. The last 2 are held for N1b + the untried research ideas (LOG 17:35).

## 2026-11-25 17:15 - Claude Code (tabr) - N1b implemented per the N1b report, CPU-tested, deployed (tabr-n1b on bruno); NOT run
- Code:
  - work/tabr/n1b_core.py: pure functions.
  - work/tabr/n1b_modal.py: one L4, retries, every artefact checkpointed under /vol/tabr2/n1b/V2.
  - work/tabr/n1b_eval.py: CPU equal-weight eval + the report's pass table.
  - work/tabr/test_n1b_core_cpu.py.
- Changes vs N1:
  - Same 124 columns; valid / test rows always use the serving rule (bank rows older than t - 4 h).
  - Arm A_past: fit rows use t - 4 h.
  - Arm B_pastH: fit rows use t - L, L = 4 + u (min(72, t - t0 - 2) - 4), u ~ U(0, 1), fixed seed per row; no test
    data used.
  - NaN-aware means (fixes nan_to_num(0)). Null embeddings (all-zero; 0.54% user / 0.016% video) are masked from the
    bank, and their own space's features are NaN.
  - Age computed for diagnostics only. Arm C (dmean-style growth for 416 / 417 / 428 / 429 / 430 / 418) is a separate
    mode.
  - PCA keys fit on non-null rows.
- Pseudo-horizon fold: fixed boosters; V2 rows' features rebuilt with the bank cut at fit_end - L (L = 12 / 24 / 36,
  plus a fixed-width 23 h bank at 36).
  - Step 0 = the same fold for the shipped N1 via the saved prune boosters in legacy mode (reproduces N1 features).
- CPU tests (synthetic, real sid XGB helpers on CPU), all pass:
  - kernel = brute force (NaN-aware, null masks, windows, min_past, age);
  - legacy kernel = original N1 kernel (max|diff| 1.2e-7);
  - step0 at L0 reproduces the saved prune preds exactly (diff 0.0);
  - each arm's L0 rescore = its own valid preds (diff 0.0);
  - B trains on staler banks than A (median age 22.6 vs 16.4 h);
  - resume skips finished work.
  - Eval dry-run on stand-in files reproduces the eqmean_check +0.000058 for sub19 - tabr2 + N1.
- Launch: python work/tabr/n1b_modal.py launch step0 (~15 min, ~$0.2) or launch v2 (step0 + A + B, ~70 min, ~$0.8).
  Then python work/tabr/n1b_eval.py.

## 2026-11-25 17:45 - Claude Code (timescreen) - Deep-research ideas 1-3 + 6: drift screen flags 8 blocks; drift-pruned XGB V2 0.84048 / 0.84042 (2 seeds) beats fe_new 0.84033; blend +0.00007 vs S1
- Siddhant 16:40: run the untried ai-deep-research ideas fast; 16:50 lifted the one-GPU-at-a-time Modal rule; 17:30 run on chow
  only (<= 3 GPUs at a time, keep >= $10 there), bruno is out of credit, krishna is for N1b.
- Idea 1, time consistency (CPU, work/timescreen/screen.py, 48 feature blocks of the 685-col champion base, tiny XGB
  per block, fit 80% of the 450k fe_hunt fit sample, scored in-window vs V2): **no block flagged**; every block's
  late/in-window edge ratio is 0.87-1.33. Block signal does not decay inside train.
- Idea 2, early-vs-late adversarial per block (fit sample vs V2): **8 blocks AUC >= 0.75**: cyclic counters 255-270
  (0.92) and 271-286 (0.92), deep 434-447 (0.89), 448-461 (0.92), 462-475 (0.92), 504-517 (0.76), 518-531 (0.90),
  588-622 (0.88). 137 columns. results/screen.json.
- Harness ablation (450k fit, eta .1, seed 0, results/ablate.jsonl): base 0.83785; drop all 8 0.83786; single drops
  -0.00001..+0.00041 (8 of 9 positive). The base run looks like a low draw (~100 trees): harness noise is larger than
  the +-0.00007 quoted for fe_hunt. Not used for decisions.
- Idea 3, full size (work/timescreen/pruned_modal.py, bruno L4, fe_new recipe 767 cols minus the 137 = 630, fit
  [0,1.15M), ES on V2, test preds from the same model):

| model | V2 | h1 | h2 | iters |
|---|---|---|---|---|
| control (685) | 0.84020 | 0.83943 | 0.84029 | 334 |
| fe_new (767) | 0.84033 | 0.83954 | 0.84048 | 316 |
| drift-pruned s0 (630) | **0.84048** | 0.83971 | 0.84052 | 352 |
| drift-pruned s1 (630) | **0.84042** | 0.83957 | 0.84057 | 260 |

  Both seeds beat fe_new (+0.00015 / +0.00009). Files: out/timescreen/pruned/driftall_s{0,1}_{v2,test}.npy
  (s0 test sha256 6e4686da9e6b, v2 349f2b64450c).
- Idea 6 (Arsen extra seeds, his scripts unchanged, --name/--seed/--cutoff only; work/arsen_port/arsen_seeds_modal.py,
  arsen_v1_seeds_modal.py, krishna): V2 + test done for minitop250 s202 0.84130 / s303 0.84099 (his s101 0.84109),
  mini101 s202+s303, d3_101 s202 (0.84072) + s303, corrected_cat s202. Stopped by Siddhant (cost) before miniraw101,
  d5, d8, tabm_ple, tabm_ple32 full fits: their V2-only preds are on tf-sharechat:/arsen_v*_seeds, not usable in blends.
- Blends (work/timescreen/blends.py, equal probability mean, V2; files out/timescreen/blends/):
  S1 (public 0.83529) 0.84174; S1 - tabr2 0.84178; + fe_new 0.84178; + seed bags 0.84180; + drift-pruned (s0)
  **0.84181 (+0.00007 vs S1)**. Hedge H1 (pruned replaces our xgb) 0.84180. All below public noise (~0.0004).
- Per-leg horizon screen (gap to the B0 blend in 0-2/2-4/4-6/6-9/9-14 h buckets): GBDT legs lose ground with hours
  (cb -0.000104/h, fe_new -0.000090/h, xgb -0.000076/h, Arsen d5/d3/d8 -0.00006/h); NN legs gain (tf +0.000101/h,
  mini101 +0.000075/h, nn +0.000038/h). Noisy (one V2 window) but a direction for the Pick-B hedge.
- Cost: bruno ~$0.3 (pruned + 11 queued jobs that never got containers; app stopped), krishna seeds ~$3-5 (est.).
- Next: chow queue (work/timescreen/queue_chow.py): drift-pruned s2, 5 colsample/subsample bags (idea 5a), 5x 40%
  negatives recalibrated (5b), stable core (idea 4), DART (report s4 #1); <= 3 L4 at a time, cap $12.

## 2026-11-25 17:50 - Claude Code - Dreaming pass #19 (due at #163): entries #154-#165
- Re-read: tabr close-out + deep research 4/5, N1 full fit, K1/H/H2 class + 50-50 blends (public 0.83526 / 0.83527 /
  0.83526), N1b coded, timescreen (LOG 17:45).
- Paid off: drift-pruned XGB (only new leg-strength gain since fe_hunt). Hours died: fixed-weight re-blends of one
  model set (7 files within 0.00004 public); TabR rounds.
- Allocation (PATHS.md): merge TOP (final selection), timescreen HIGH (chow queue), N1b as set by Siddhant, Arsen
  seeds starved on cost, re-weighting dead.
- Heuristics now wrong: "255-286 counters are not a drift lever"; "harness seed noise +-0.00007".
- Lessons added: drift != decay (refit after dropping drifting blocks); check Modal credit (billing report) before
  fanning out GPUs.
- Watermark: last pass = entry #166 (this), next due #176.

## 2026-11-25 18:40 - Claude Code (timescreen) - XGB rank:pairwise (global, no qid) on V2: 0.83646 vs logistic 0.84048 (-0.0040); DEAD
- Why: Siddhant asked to test a ranking objective on XGB (Muse's ranking-loss idea; never run on a GBDT here). Legal form:
  one global group over the fit rows, no request_id / no request or time grouping. Kill test declared before the result:
  below the paired logistic control on V2 = dead.
- Setup: work/timescreen/chow_xgb.py on modal-acct-c (one L4), launcher work/timescreen/queue_chow3.py. Same 630 drift-pruned
  cols, PARAMS (depth 6, eta .05, mcw 20, colsample .7, subsample .85, lambda 10), seed 0, fit [0,1.15M), ES 100 on V2.
  Control = driftall_s0 (binary:logistic) V2 0.84048 (chk 0.84054).
- rankpw_s0 (pair_method mean, 1 pair/row, defaults otherwise): **V2 0.5, 1 iteration** - constant predictions. Likely cause
  (not proven): lambdarank_normalization (default on) scales grad/hess by ~log2(S)/S on a single 1.15M-row group, so the
  hessian sum stays under min_child_weight 20 and no tree splits. ~1 min L4.
- rankpw_s0b (mean, 8 pairs/row, lambdarank_normalization=False): **V2 0.83646, h1 0.83585, h2 0.83646, best iter 16**,
  3.3 min, wall 7.5 min. -0.0040 vs control on both halves. Outputs on volume ts-sharechat /ts/out/rankpw_s0b_{v2,test}.npy
  (raw ranking scores, not probabilities), model json alongside.
- Reading: it peaked at round 16 and early-stopped, so the step size is probably mis-scaled for the unnormalized pairwise
  gradients; a tuned run (lower eta) might close part of the gap. Closing 0.004 and then adding blend value is not credible
  given the NN record (pairwise add-on -0.00025, hinge main loss -0.0008, corr 0.99 with BCE). Not retried.
- Verdict: DEAD by the pre-declared kill test. No blend check (rank scores would need a Platt map; rank averaging is banned).
- Cost: ~$0.25 on chow (8.7 L4-min).
- Lesson: XGBoost ranking objectives on one huge group need lambdarank_normalization=False, and pair_method "mean"
  (default topk only pairs the top-k rows); even then binary:logistic wins for global AUC on this data.

## 2026-11-25 18:50 - Claude Code (timescreen) - rank:pairwise XGB blend check: 0 on every arm; stays DEAD
- Why: Siddhant asked whether the weaker rank leg (V2 0.83646) still lifts the blend. CPU, V2 only, no files written.
  Code: work/timescreen/rank_blend.py. Base = B6_swap_ourxgb_for_new (21 legs, V2 0.84183, h2 0.84202). Rank scores mapped
  to probability by a Platt fit on V2 h1 labels only (no rank averaging). Control = its logistic twin driftall_s0 added the same way.
- Diversity: Spearman rank leg vs B6 0.9717 (twin 0.9953) - more decorrelated, but 0.004 weaker.
- Equal weight, +1 leg: prob mean dV2 -0.000008 / dh2 -0.000013 (twin -0.000001 / -0.000004); logit mean dV2 -0.000006 /
  dh2 -0.000004 (twin -0.000002 / -0.000007). Blocks up 3-4/8 = noise.
- Diagnostic weight sweep (picked on h1, read on h2; not for files): best h1 pick w .02 -> dh2 -0.000003; w .1 -> -0.000055,
  w .3 -> -0.000425. No weight helps.
- Verdict: no blend value at any weight. Fifth instance of "decorrelated but weaker adds nothing" (LESSONS: strength over
  decorrelation). Ranking-objective question closed for both NN and GBDT.

## 2026-11-25 19:00 - Claude Code (tabr) - **N1b arm A = a better XGB: V2 0.84116 vs plain XGB 0.84100 (+0.00016), ahead in 7 of 8 blocks, biggest gains in the LATER blocks (+0.00043 / +0.00048)**; equal-mean +0.000066 (8/8)
- **Headline:**
  - Alone, N1b arm A beats plain XGB (0.84116 vs 0.84100), the first neighbour model to do so.
  - It is ahead in 7 of 8 V2 time blocks. Its biggest gains are in the later blocks (+0.00043 at 12.0-13.2 h,
    +0.00048 at 8.1-9.7 h).
  - That is the direction we want, since test is further out in time (0-78 h after train end).
  - The shipped N1 was -0.00027 alone; the only change is the neighbour rule for TRAINING rows.
- What arm A is:
  - N1's exact 124 columns on the 1771ead8 XGB recipe (depth 6, eta .05, 3 parallel trees, 2 seeds, ES on V2 like the
    xgb leg).
  - Training rows now see only bank rows older than t - 4 h, the serving rule. N1 let them see 54% future neighbours.
  - Plus NaN-aware neighbour means (fixes N1's nan_to_num(0)) and null-embedding masking.
  - Code: work/tabr/n1b_core.py + n1b_modal.py. Run: Modal modal-acct-k (bruno has no credit), one L4.
- Seeds: 0.84098 (518 rounds) / 0.84097 (492). 2-seed mean 0.84116.
  - N1 seeds were 0.84054 / 0.84056; plain XGB 0.84091 / 0.84072.
  - Neighbour columns = 12.2% of gain.
- Per V2 block (8 equal-size contiguous blocks; "ens" = the public-best 19-model equal-probability mean "sub19"):

| block | hours after fit end | sub19 AUC | arm A alone - plain XGB | sub19 - tabr2 + arm A, vs sub19 | vs sub19 - tabr2 + N1 |
|---|---|---|---|---|---|
| 1 | 0.0-2.1 | 0.83728 | +0.00013 | +0.000108 | +0.000001 |
| 2 | 2.1-3.9 | 0.84117 | +0.00023 | +0.000117 | +0.000007 |
| 3 | 3.9-5.8 | 0.84119 | -0.00023 | +0.000026 | +0.000003 |
| 4 | 5.8-8.1 | 0.84136 | +0.00038 | +0.000075 | +0.000005 |
| 5 | 8.1-9.7 | 0.84910 | +0.00048 | +0.000122 | -0.000021 |
| 6 | 9.7-10.9 | 0.83621 | +0.00005 | +0.000013 | -0.000019 |
| 7 | 10.9-12.0 | 0.83692 | +0.00014 | +0.000017 | +0.000040 |
| 8 | 12.0-13.2 | 0.84475 | +0.00043 | +0.000088 | +0.000049 |
| all V2 | 0-13.2 | 0.84174 | **+0.00016 (7/8)** | **+0.000066 (8/8)** | +0.000008 (6/8) |

- Equal-mean, other compositions: sub19 + arm A +0.000035. For comparison, N1: sub19 - tabr2 + N1 +0.000058,
  sub19 + N1 +0.000027.
- Pass table (report "N1b neighbour feature improvements"):
  - solo >= N1 - 0.0001: PASS.
  - equal-mean swap >= 0 with >= 5 / 8 blocks: PASS (8 / 8).
  - fit-vs-valid drift of (nbr - own) <= 0.01 SD: FAIL. feature418 -0.025, feature53 -0.030, feature430 -0.014 SD.
    Cause: training neighbours are fresher (median age 8.0 h) than valid ones (16.7 h); arm B (lags 4-72 h)
    targets this.
  - Stability (bank aged 12 / 24 / 36 h) and A vs B: pending, same job.
- Step 0 (same job): the shipped N1 under aged banks.
  - Solo vs plain XGB: -0.00025 / -0.00031 / -0.00064 / -0.00081 at L 0 / 12 / 24 / 36 h.
  - Equal mean sub19 - tabr2 + N1: +0.000049 / +0.000049 / +0.000045 / +0.000047. Flat, so N1 stays safe in blends.
- Files:
  - out/tabr/n1b/V2/A_past_va.npy (sha256 ef6c085f4071), blendable V2 preds: fit [0, 1.15M), predicts V2 rows.
  - Boosters A_past_s{0,1}.ubj on krishna sid-sharechat:/tabr2/n1b/V2/.
  - No test preds yet; the full fit follows the A-vs-B decision.

## 2026-11-25 19:05 - Claude Code - Dreaming pass #20 (early, Siddhant's request): entries #166-#169
- Re-read: #166-#169 since pass #19 (timescreen rank:pairwise dead, its blend check 0, N1b arm A).
  #1-#165 are covered by passes #13 (full re-read 10:45) to #19.
- Paid off:
  - N1b arm A (point-in-time neighbour features): XGB alone +0.00016 over plain XGB, 7 / 8 blocks; equal mean +0.000066
    (8 / 8). The first retrieval artefact to add leg strength.
  - The free pseudo-horizon fold (step 0: N1 safe in blends at aged banks).
- Hours died: rank:pairwise (dead); ~45 min of N1b data staging after bruno ran out of credit.
- Allocation (PATHS.md notes #20): merge TOP; N1b HIGH (finish A / B, full fit of the winner on krishna, test csv
  ~20:45); timescreen HIGH; no new research paths.
- Heuristics now wrong: "retrieval features add only diversity"; "±4 h exclusion is serving-consistent"; "one GPU job
  at a time" (lifted 16:50).
- Lessons added: point-in-time cross-row features (19:00 entry); check the target workspace's volumes before moving a job.
- Watermark: last pass = entry #170 (this), next due #180.

## 2026-11-25 18:50 - Claude Code (timescreen) - Ideas 4/5/7 + DART on chow: stable-core XGB 3-seed V2 0.84121 (best XGB leg); drift-robust 22-leg blend TS_A V2 0.84184 (+0.00010 vs S1); grid denoising DEAD
- Compute: modal-acct-c only (Siddhant 17:30), <= 3 L4 at a time, ~$2.70 spent (est.), > $20 left (>= $10 kept).
  work/timescreen/chow_xgb.py (xgboost 2.1.4: 3.0.3 died with cuMemCreate CUDA_ERROR_INVALID_VALUE on chow's L4),
  queue_chow.py / queue_chow2.py, results/chow_runs.jsonl. Data = local out/fe_hunt/full X minus the 137 drift cols
  (630 cols), uploaded as 14 x 500 MB parts (one 6.5 GB put was reset twice). Matrix check: pruned s0 on chow 0.84054
  vs 0.84048 on bruno (xgboost version only).
- Results (V2, fit [0,1.15M), ES on V2, test preds from the same model):

| leg | recipe | seeds V2 | leg (prob mean) V2 |
|---|---|---|---|
| drift_pruned | fe_new 767 minus 137 drift cols | .84048 .84042 .84054 .84043 | 0.84089 |
| bagcs (5a) | pruned + colsample .6 / subsample .8 | .84051 .84025 .84043 .84063 .84047 | 0.84097 |
| negds (5b) | pruned, all pos + 40% neg, p'=pw/(pw+1-p) | .84039 .84041 .84039 .84055 .84033 | 0.84100 |
| **stablecore (4)** | base 685 minus drift (548), mcw 80, colsample .5, forest 3 | **.84109 .84098 .84110** | **0.84121** |
| dart (report s4 #1) | pruned, DART eta .1 drop .1, 600 rounds | .83956 | 0.83956 |

  Stable-core one-change arms (single seed, not adopted): all 630 cols 0.84094; mcw 160 + colsample .4 0.84093;
  forest 5 0.84097. Folding them into the stable-core leg: 0.84122 solo, blend -0.000002 -> not used.
  For reference: sid xgb 2-seed 0.84100, fe_new 0.84033. Stable core is the strongest XGB leg we have.
- Idea 7 (grid denoising, Upstage): DEAD. 0 of 584 numerics sit on a non-integer arithmetic grid (200k-row scan).
- Blends (equal probability mean, work/timescreen/blends.py):
  S1 0.84174; S1 - tabr2 0.84178; B4 all new legs 0.84182; B6 our xgb + fe_new swapped for the new drift-robust XGB
  legs 0.84183; **B6 + dart = TS_A 0.84184 (h1 0.84094, h2 0.84201), +0.00010 vs S1**. DART kept: solo below the
  report's 0.8398 bar but blend +0.00001 (Siddhant: keep any positive V2 gain). Removing cb: +0.000002 (kept).
  Pick-B alternatives were near-duplicates (family-4 robust -0.000026, Spearman 0.99995 vs TS_A): not built.
- **File: out/timescreen/blends/TS_A_drift_robust_22.csv, sha256 8265e6ce3a37**, 1,037,090 rows, ids == sample_submission,
  range 5.5e-05..0.622, mean 0.0494, Spearman vs 1_all_eq (public 0.83529) 0.99978. NOT submitted (Siddhant submits).
  22 legs: cb, nn, tf, realmlp; Arsen v2 d3_101/mini101/minitop250 (3-seed bags), miniraw101 (2), lgb31ord; Arsen v1
  d5, d8, cat (2-seed bag), tabm_ple/ple32/rawple/raw42/raw48; drift_pruned, bagcs, negds, stablecore, dart.
  No tabr2, no N1 (horizon risk, LOG 16:15 caution).

## 2026-11-25 19:30 - Claude Code (timescreen) - Segment score-level audit (Sam's idea B, CPU): offsets flip sign between V2 halves, lose on h2; even the in-sample ceiling is +0.00007. DEAD
- Why: global AUC includes cross-segment pairs, which depend only on relative score levels (Kallus & Zhou 2019). If a
  segment's base rate moved, a few logit offsets could fix it. Siddhant OK 19:20. Code work/timescreen/segment_audit.py,
  results/segment_audit.json. Base = B6 (21-leg equal prob mean, V2 0.84184, h1 0.84094, h2 0.84201).
- Segments, defined against fit rows [0, 1.15M) only: top author (feature23 mode, 44.2% of fit rows), seen user
  (feature5; 5.3-5.8% of V2 rows), seen item (feature18; 87-91%).
- Calibration (actual / predicted rate): top author h1 0.998 -> h2 **0.905**; rest 0.971 / 0.962; seen user 1.039 / 0.915;
  unseen user 0.976 / 0.945; seen item 0.974 / 0.943; unseen item 1.018 / 0.948. The top author's relative level moves
  inside V2, but not in a direction h1 predicts.
- Offsets fitted on h1 (logloss, base logit fixed, global shift free), judged on h2; signs re-fitted on h2:

| offsets | h1 fit | h2 fit | dh2 | dV2 | h2 blocks + | h2 in-sample ceiling |
|---|---|---|---|---|---|---|
| top author | +0.033 | -0.071 | -0.000078 | -0.000031 | 0/4 | +0.000050 |
| seen user | +0.073 | -0.037 | -0.000055 | -0.000012 | 1/4 | +0.000012 |
| seen item | -0.053 | -0.005 | -0.000016 | -0.000009 | 2/4 | +0.000001 |
| all 3 additive | | sign flips | -0.000154 | -0.000057 | 1/4 | +0.000061 |
| 7 cells (diagnostic) | | sign flips | -0.000149 | -0.000042 | 0/4 | +0.000069 |

- Verdict: DEAD. Offsets flip sign between halves 6.5 h apart, so they cannot be carried to a 0-78 h test. Even fitted
  on h2 itself, segment levels are worth <= +0.00007. Cross-segment misordering is real but tiny on this blend.
- Also closed in the same reply to Sam (CPU checks, no run): per-leg probability scale (22 B6 legs: V2 mean pred
  0.0457-0.0569 vs actual 0.0489, logit SD 1.81-2.55; negds already recalibrated; no class-weighted legs); raw dims are
  in no XGB leg of file #2. fe_hunt's 82 ratio cols are all within counters 189-252 (none in the dropped drift blocks);
  stable-core params + those cols (sc630_s50) 0.84094 vs stable-core 0.84098-0.84110.

## 2026-11-25 19:20 - Claude Code (tabr) - N1b arm B done; KEEP BOTH A and B. Time-aware ensembling idea ("trust early-strong models early, late-strong models late") tested on the pseudo-horizon fold: the plain 50/50 A+B mean wins
- Arm B (training rows see neighbours staled by L ~ U(4, 72 h), like serving at test horizons):
  - V2 0.84106 (seeds 0.84086 / 0.84093; best rounds 422 / 376; neighbour cols 10.2% of gain).
  - **Flat under aged banks: 0.84106 / 0.84109 / 0.84106 / 0.84110 at L 0 / 12 / 24 / 36 h**, always above plain XGB
    0.84100.
  - Arm A: 0.84116 / 0.84111 / 0.84097 / 0.84086. Best on today's V2, but it decays below XGB beyond ~24 h.
  - Test sits 0-78 h out (median ~40 h).
  - Arm B's fit-vs-valid drift is still -0.027..-0.037 SD (the check uses the valid rows' L0 rule, so it does not see
    B's lags; the pseudo-horizon curve is the relevant measure).
- **Siddhant (19:15): keep both A and B in the ensemble;** later the ensemble can trust A early and B late. Recorded
  here as the "horizon-aware ensembling" trick.
  - Legal form: the weight is a function of each test row's OWN timestamp (hours since train end, a train constant),
    so it stays row-independent.
  - Rules: fit it only on train / V2 / pseudo-horizon folds, never on test statistics; and pick it by a simple
    judgment rule, not a weight search (Caruana is banned).
- First test (CPU, pseudo-horizon fold, V2 rows; the effective neighbour staleness of a row = hours after fit end + L;
  logit mixes):

| bank age L | A | B | **50/50 A+B** | hard gate A -> B (w_A 1 -> 0 over 6-30 h) | plain XGB |
|---|---|---|---|---|---|
| 0 h | 0.84116 | 0.84106 | **0.84122** | 0.84117 | 0.84100 |
| 12 h | 0.84111 | 0.84109 | **0.84120** | 0.84116 | 0.84100 |
| 24 h | 0.84097 | 0.84106 | **0.84113** | 0.84107 | 0.84100 |
| 36 h | 0.84086 | 0.84110 | **0.84111** | 0.84110 | 0.84100 |

  - Soft gates (w_A 0.65 -> 0.35, 0.6 -> 0.4, 0.55 -> 0.45 over 6-30 h) vs 50/50: about 0 at 0-24 h,
    +0.00001..+0.00002 at 36 h. Right direction, inside noise.
  - Reading: A and B make partly different errors (different training staleness). Averaging them beats picking one
    per hour; a hard gate throws that diversity away.
  - **The 50/50 A+B N1b leg is +0.00022 over plain XGB at L0 and still +0.00011 at L36.**
- When gating could pay: models whose horizon curves cross by much more than 0.0003, i.e. a strongly early-strong
  model (recency features, fresh-bank neighbours) next to a strongly late-strong one (drift-pruned inputs,
  horizon-matched cross-row features). Keep the gate soft (weights never 0 / 1) to keep the diversity.
- Files:
  - out/tabr/n1b/V2/{A_past,B_pastH}_va.npy;
  - ph_{arm}_{L12,L24,L36,L36w23}.npy; summary_v2.json;
  - boosters on krishna sid-sharechat:/tabr2/n1b/V2/.
- No full fit run (Siddhant: only on his go). The full-fit code writes per-arm folders, so A and B can run in
  parallel (~1 h, ~$1 each).

## 2026-11-25 19:35 - Claude Code (tabr) - N1b pass table (CPU, n1b_eval.py, 200 paired bootstraps): A and B both beat N1 in the equal mean at every bank age; best = A and B as TWO legs, +0.000078 flat 0-36 h
- Equal mean (sub19 - tabr2 + candidate) vs sub19 (V2 0.841745), by bank age L = 0 / 12 / 24 / 36 h, blocks > 0 at L0:

| candidate | 0 h | 12 h | 24 h | 36 h | blocks+ |
|---|---|---|---|---|---|
| N1 (shipped; prune proxy) | +0.000049 | +0.000049 | +0.000045 | +0.000047 | 7/8 |
| N1b arm A | +0.000066 | +0.000064 | +0.000061 | +0.000060 | 8/8 |
| N1b arm B | +0.000053 | +0.000054 | +0.000054 | +0.000057 | 7/8 |
| A+B 50/50 as ONE leg | +0.000059 | +0.000059 | +0.000058 | +0.000059 | 8/8 |
| **A and B as TWO legs** | **+0.000078** | **+0.000078** | **+0.000076** | **+0.000077** | 7/8 |

- Solo slope L36 - L0 (paired bootstrap SE):
  - N1 -0.00056 (0.00011); A -0.00030 (0.00011); **B +0.00004 (0.00007)**. B is ~4.6 SE flatter than N1.
- Pass table (report rules):
  - solo >= N1 - 0.0001: A pass, B pass.
  - equal-mean swap >= 0 with >= 5 / 8 blocks: both pass.
  - equal mean at L24 / L36 >= N1 and > 0: both pass.
  - "Equal-mean slope flatter than N1 by > 2 SE": neither (A -0.46, B +1.01 SE). This check cannot discriminate,
    because N1's equal-mean curve is already flat (-0.000002); on SOLO slopes B passes by a wide margin.
  - Drift <= 0.01 SD: both fail (-0.014..-0.037). The check uses valid rows at L0 and does not capture B's lagged
    training; the pseudo-horizon curve is the relevant measure.
  - Rule "choose B over A": False (B loses exactly 0.0001 solo at L0).
- **Decision (Siddhant 19:15): keep both A and B.** As separate legs they give the best and flattest equal-mean gain
  (+0.000078). Separate legs also give the sid-XGB family more weight, which helped here.
- Quintile reading (video-similarity quintiles, L0, vs plain XGB):
  - N1 lost -0.00151 in the lowest quintile (novel videos).
  - A -0.00003, B +0.00034 there: the past-only rule removes N1's novel-video penalty.
- Next (not run; full fits on Siddhant's go only): A and B full fits in parallel on krishna, ~1 h, ~$1 each; per-arm
  output folders FULL_A_std / FULL_B_std.

## 2026-11-25 19:40 - Claude Code (timescreen) - Round 2: stable core 6 seeds (leg 0.84124); EDA shows drift is MULTIVARIATE (no column > 0.62 alone); core still fingerprints time via timestamps; 2 arms on chow
- Stable-core seeds 33-35 (Siddhant 18:55 "3 more seeds"): 0.84107 / 0.84100 / 0.84098; with s30-32 the 6-seed leg
  V2 **0.84124**. B6 + dart (TS_A recipe) with the 6-seed leg: V2 0.84184 (unchanged at 5 decimals).
- EDA round 2 (work/timescreen/eda2.py, results/eda2_cols.csv; fit sample vs V2, train-only):
  - Univariate early-vs-late AUC of all 685 base cols: median 0.510, max 0.619. 129 of the 137 dropped cols are < 0.6
    alone; 0 unflagged cols >= 0.7. Many dropped cols carry strong, stable signal (cyclic counters |AUC-.5| 0.06-0.07 in
    fit AND V2). The block-level 0.78-0.92 came from column COMBINATIONS that fingerprint time.
  - Sign flips fit -> V2 with signal >= 0.01: 10 cols, 6 of them in deep_588_622 (dropped).
  - Clock-hour z-scoring with fit-sample stats: univariate drift 0.613 -> 0.508 but signal 0.0127 -> 0.0096. Not pursued.
- EDA round 3 (eda3.py): adversarial XGB AUC full base 0.983, stable core **0.938**. Core adversarial gain:
  feature3 (hour) 36%, feature58 16%, age58 13%, feature59 12%, age59 9%, feature254 4%, feature253 2%.
  feature57-59 are absolute epoch timestamps (test beyond train range by construction).
  Train-fitted PCA-2 per dropped block keeps signal with less time fingerprint (drift raw -> PC2 / signal raw -> PC2):
  cyc_255_270 .929 -> .822 / .589 -> .578; deep_434_447 .908 -> .556 / .629 -> .571; deep_504_517 .782 -> .549 /
  .710 -> .647; deep_518_531 .910 -> .653 / .627 -> .586.
- Arms launched on chow (2 seeds each, stable-core params): scnots = core minus feature57/58/59 (ages kept);
  scpca = core + 16 PCA cols (out/timescreen/upload/PCA16_*.npy, PCA fitted on 300k fit-window rows).
- Ops: two queue drivers ran at once (a backgrounded `&` launch survived); no container had started, both killed, app
  stopped. After a session restart 3 calls sat in backlog with 0 runners (no L4 capacity): app stopped, redeployed with
  gpu = [L4, A10G, T4]. Chow billing: $4.89 this month to the last full hour; > $20 left.
- Ideas list: research/ideas-round2-timescreen.md (7 ranked ideas; full refits deferred by Siddhant 19:30).

## 2026-11-25 19:45 - Claude Code - Dreaming pass #21 (early, Siddhant's request): all deep-research-idea work, #165-#175
- Re-read: timescreen rounds 1-2 (#165, #171, #175), rank:pairwise (#167-#168), N1b A (#169) and B / pass table
  (#173-#174), segment audit (#172), passes #19-#20.
- Paid off, both time hygiene: drift-pruned + stable-core XGB (leg 0.84124 vs 0.84100; TS_A +0.00010 vs S1) and
  N1b past-only neighbours (two legs +0.000078, flat over bank ages).
- Dead: rank:pairwise, segment offsets, more regularisation, grid denoising; DART kept only for +0.00001.
- Hours died: chow staging (~45 min), duplicate drivers + GPU backlog (~20 min), the account stop-and-move.
- Allocation (PATHS.md): merge TOP; timescreen HIGH (round-2 arms, then stable core x N1b, drift-robust CatBoost);
  N1b full fits on Siddhant's go; full refits of the drift-robust XGB legs required before any TS_A-type file ships.
- Heuristics now wrong: "block AUC 0.9 = drifting columns" (it is combinations); "regularisation used up" (inputs
  still fingerprint time, core 0.938).
- Lessons added: multivariate time fingerprints; Modal backlog-without-runners = no capacity, one driver only.
- Watermark: last pass = entry #176 (this), next due #186.

## 2026-11-25 19:55 - Claude Code (tabr) - Do our models decay differently over time? YES (xgb / nn / tf gain ground late, cb / dcn / tabr lose it). A time-aware ensemble rule works on held-out folds, but most of its gain is static strength reweighting; the pure time part is small (+0.00003..+0.00006 on rows >= 18 h)
- Asked by Siddhant (19:40): why does "A and B as 2 models" score well, and do all our models have a time-based decay
  we can exploit with a time-aware ensemble? CPU, free.
- Scripts:
  - work/tabr/horizon_profiles.py -> results/horizon_profiles.json;
  - work/tabr/time_aware_ens.py -> results/time_aware_ens.json.
- **Why A + B as two legs helps: mostly FAMILY WEIGHT.** Equal-prob mean on V2 vs sub19 (0.841745), blocks+:

| added to the 18 others (sub19 - tabr2) | delta | blocks+ |
|---|---|---|
| plain XGB once (= drop tabr2) | +0.000032 | 7/8 |
| plain XGB twice | +0.000041 | 6/8 |
| A | +0.000066 | 8/8 |
| A + B | +0.000078 | 7/8 |
| A twice | **+0.000089** | 8/8 |

  - A twice beats A + B on V2 (which favours A). Under equal weights, a strong XGB-family leg is under-weighted, and
    a second slot acts as a weight (Caruana had wanted xgb at ~.14 vs equal .05).
- **Per-model time profiles** (relative AUC = leg - mean of the 8 legs in the same 6 h bucket, which cancels day /
  night difficulty; slope per 10 h after the fit end):

| leg | K1 (0-38 h) | V1 (0-30 h) | K3 (0-24 h) | pattern |
|---|---|---|---|---|
| nn (TabM c5) | +0.00017 | +0.00020 | +0.00019 | gains ground late, 3/3 |
| tf (transformer) | +0.00010 | +0.00015 | +0.00032 | gains ground late, 3/3 |
| xgb | +0.00011 | +0.00021 | +0.00032 | gains ground late, 3/3 |
| cb (CatBoost) | -0.00012 | +0.00022 | -0.00040 | loses late, 2/3 |
| dcn | -0.00026 | -0.00045 | -0.00062 | loses late, 3/3 |
| tabr (merge-2) | -0.00031 | -0.00019 | +0.00009 | loses late, 2/3 |

  - dcn2 and tf_lr6 are mixed. Over a 40 h horizon these slopes add up to 0.0004-0.0025 between legs.
  - The N1b pseudo-horizon fold gives the same picture for the neighbour legs: A decays (-0.00030 over 36 h of bank
    age), B is flat.
- **Time-aware ensemble, leave-one-fold-out** (8 legs; each leg's slope estimated on the OTHER two long folds):
  - Weight = exp(g * z_leg * max(h - 6, 0) / 30), where h = the row's own hours after the fit end (row-independent)
    and z = slope / mean |slope|.
  - g fixed at 0.25 / 0.5 up front; no search. Prob mean vs the equal mean of the same legs.

| held-out | g = 0.5: all | rows >= 18 h | static reweight vs equal | **time-aware vs static: all / >= 18 h / < 18 h** |
|---|---|---|---|---|
| K1 | +0.000114 | +0.000207 | +0.000099 | +0.000014 / **+0.000064** / -0.000037 |
| V1 | +0.000060 | +0.000129 | +0.000045 | +0.000015 / **+0.000033** / +0.000001 |
| K3 | +0.000111 | +0.000148 | +0.000104 | +0.000007 / **+0.000049** / -0.000015 |

- Reading:
  - Most of the gain is STATIC (late-strong legs are also the strong legs, so the rule up-weights strength).
  - The time component on its own is positive on 3 / 3 held-out folds: +0.00003..+0.00006 on rows >= 18 h, ~0 or
    slightly negative early.
  - Test rows are mostly late (median ~40 h), the regime where it helps.
- Limits:
  - Only 8 legs have long-fold preds (xgb cb nn tf dcn dcn2 tabr tf_lr6). The 13 Arsen legs and RealMLP have V2
    only (0-13 h), so their late profile is unknown.
  - A static strength reweight is a weight choice; with Caruana banned it must be a judgment rule.
- Possible next steps (not done):
  - (1) A time tilt only among legs with profiles (our 4 + N1b A / B).
  - (2) K1-fold runs of Arsen's models to get their profiles (GPU, several $).
  - (3) Deliberately early- / late-strong twins (as N1b A / B) for other families.

## 2026-11-25 19:50 - Claude Code - Decision (Siddhant): privileged-information distillation is NOT pursued
- Idea (Sam, "big moves" note #2): a teacher that also sees train-only future item engagement (other users' watch rate in
  the next N hours) gives soft targets to a row-feature student.
- Siddhant: "we shouldnt do this". Reasons on record: same method family as the banned request_id teacher->student
  distillation (other rows' labels tied to THIS row reach its training target); behaves like target encoding fitted on
  future data, which did not transfer (LOG #12, brief §6.4). No compute was spent.
- Not affected: plain ensemble distillation (teacher = out-of-fold predictions from each row's own features; its soft
  target for a row is a function of that row only). Still open, prompt drafted for a separate session.
- Brief §A.1 updated with this row.

## 2026-11-25 20:00 - Claude Code (aggrule) - Row-local aggregation rules over TS_A's 22 legs (Sam's idea 1, CPU): power mean p=3 is the h1 pick, h2 +0.000030 but only 4/8 blocks positive. DEAD; keep the probability mean
- Script: work/aggrule/aggrule.py (CPU, ~3 min, legs loaded via work/timescreen/blends.py like segment_audit.py),
  results work/aggrule/results/aggrule.json. No model trained, no submission file built, no GPU.
- Every rule uses only that row's 22 leg outputs (no cross-row ranks, no test statistics, no fitted weights).
  Reference = probability mean = TS_A (V2 0.84184, h1 0.84094, h2 0.84201). Deltas vs TS_A:

| rule | V2 | dV2 | dh1 | dh2 | blocks + |
|---|---|---|---|---|---|
| power p=0.5 | 0.84182 | -0.000017 | -0.000015 | -0.000019 | 2/8 |
| power p=1 (TS_A) | 0.84184 | 0 | 0 | 0 | - |
| power p=1.5 | 0.84185 | +0.000014 | +0.000011 | +0.000016 | 5/8 |
| power p=2 | 0.84186 | +0.000022 | +0.000019 | +0.000026 | 5/8 |
| **power p=3 (h1 pick)** | 0.84187 | +0.000028 | +0.000025 | +0.000030 | **4/8** |
| power p=4 | 0.84186 | +0.000021 | +0.000022 | +0.000017 | 4/8 |
| geometric | 0.84180 | -0.000040 | -0.000034 | -0.000046 | 2/8 |
| logit mean | 0.84180 | -0.000037 | -0.000031 | -0.000043 | 2/8 |
| trim 1 each end | 0.84183 | -0.000012 | -0.000016 | -0.000004 | 3/8 |
| trim 2 each end | 0.84182 | -0.000024 | -0.000027 | -0.000016 | 1/8 |
| median | 0.84173 | -0.000105 | -0.000075 | -0.000128 | 2/8 |

- Gate (h1 pick, confirm on h2, >= 6/8 blocks, h2 >= +0.00003): p=3 h2 +0.0000304 (on the line) but block deltas
  (x1e-6) +51 +126 -6 -70 +96 +121 -41 -61 = 4/8 -> FAIL. p=2 also fails (h2 +0.000026, 5/8).
- What is real: the ordering in p is monotone and identical on both halves (geometric < logit < p=0.5 < p=1 < p=1.5
  < p=2 < p=3, peak ~p=3), so "upweight the most confident leg per row" is a consistent tilt. But it is ~+0.00003
  and does not hold inside time blocks (gains sit in blocks 1, 2, 5, 6; losses in 3, 4, 7, 8), so most of it is
  cross-block pair ordering, not a within-period gain. Trimming and median lose: the extreme legs carry signal.
- Recommendation to merge owner: keep the plain probability mean (p=1). Do not switch rules for the final files.

## 2026-11-25 19:55 - Claude Code (timescreen) - Round-2 arms: timestamp drop -0.0002, PCA block summaries -0.0001, stable core x N1b-A +0.00002, numeric CatBoost core blend-negative: all DEAD. N1b A + B as separate legs next to TS_A: +0.000025 (6/8)
- All on chow (stable-core params, 2 seeds unless noted; reference = stable-core 6-seed mean single-seed V2 0.84104):

| arm | change | V2 seeds | vs core | verdict |
|---|---|---|---|---|
| scnots | core minus raw timestamps feature57/58/59 (ages kept) | 0.84085 / 0.84084 | -0.0002 | dead: timestamps carry signal at 0-14 h |
| scpca | core + 16 train-fitted PCA cols of the 8 dropped blocks | 0.84106 / 0.84085 | -0.0001 | dead |
| scn1b | core + N1b arm A past-only neighbour cols (66 user + 66 video + 2 ages; V2 only, no test cols) | 0.84108 / 0.84104 | +0.00002 | dead as one model |
| cbcore | numeric CatBoost on the 548-col core, lr .05 d8 l2 10, 1435 it (1 seed) | 0.83876 | (cb leg 0.83978) | TS_A + cbcore -0.000013, cb->cbcore -0.000006: dead |

- Blend check with N1b's own V2 preds (krishna sid-sharechat:/tabr2/n1b/V2/{A_past,B_pastH}_va.npy, solo 0.84116 /
  0.84106): TS_A 0.841840 -> **+ A 0.841861 (+0.000021, 6/8) -> + A + B 0.841865 (+0.000025, 6/8)**. Stable core and
  N1b overlap inside one model but add as separate legs. Needs N1b full-fit test preds (tabr path, Siddhant's go).
- Round-2 idea list status (research/ideas-round2-timescreen.md): #2, #3, #4 (as one model), #5 dead; #6 (more
  adversarial drops) not run: the timestamp drop, the strongest remaining fingerprint, lost -0.0002. #7 not run.
- Chow spend (driver estimate) ~$5.8; billing to the last full hour $4.89; > $20 left. App ts-chow-cb added.

## 2026-11-25 20:14 - Claude Code - Decision (Siddhant): final files use the PLAIN probability mean (p=1), not a power mean
- Context: aggrule (LOG 20:00) found power mean p=3 at h1 +0.000025 / h2 +0.000030, 4/8 blocks (fails the 6/8 gate; would
  pass the any-positive keep rule). Monotone in p on both halves, so the tilt is real in direction but ~1/10 of
  public noise (~0.0004).
- Review note on that entry: the block deltas average +0.000027 (= the overall gain), so the gain is within-period on
  average, just uneven (+-0.0001 per block); it is not mainly cross-block ordering.
- Siddhant: "Plain mean (p=1)". The two final files keep the equal probability mean (the rule with public evidence:
  0.83529 beat every weighted variant).

## 2026-11-25 20:42 - Claude Code (timescreen) - Ratios inside the 8 dropped drift blocks (Sam's idea A, CPU): screen 0/2528 pass; post-hoc harness seed 0 +0.00037, seed 1 -0.00066. DEAD
- Why: Sam's idea A - a within-block ratio (short/long window) might cancel a platform-wide level shift and keep the
  relative signal of the 137 dropped drift columns. Siddhant OK 19:35. Code work/timescreen/ratio_screen.py,
  ratio_harness.py; results/ratio_screen.json, ratio_harness_runs.jsonl.
- Step 1 screen (150k fit rows vs 150k V2 rows, 2528 within-block ratios a/b): declared gate adv < 0.60, target AUC
  >= 0.58 on fit and V2, same direction, > best parent + 0.005 -> **0 pass** (no parent column exceeds 0.570, so the
  0.58 floor was above the blocks' ceiling). Ratio adversarial AUC median 0.519 vs 0.532 for the less-drifting parent;
  37% of ratios drift more than both parents. Best ratio feature279/feature282 0.570 vs parent 0.564.
- Step 2, POST-HOC (relaxed gate, 509 pass; top 40 by V2 AUC after |spearman| <= 0.95 de-dup), fe_hunt harness
  (450k fit sample, all V2, eta .1, ES 60), base = stable-core 548 cols:

| arm | seed 0 V2 / h1 / h2 | seed 1 V2 / h1 / h2 |
|---|---|---|
| base548 | 0.83786 / 0.83677 / 0.83833 | 0.83837 / 0.83751 / 0.83859 |
| + 40 ratios | 0.83823 / 0.83724 / 0.83862 | 0.83771 / 0.83708 / 0.83767 |
| delta | **+0.00037** | **-0.00066** |

  Ratios took 2.6-3.4% of split gain. 2-seed mean -0.00015, signs disagree. The harness itself spreads 0.0005 between
  base seeds (~100 trees at eta .1), so it cannot resolve effects below ~0.0005.
- Verdict: DEAD. No GPU run. Drift in these blocks is multivariate (LOG 19:40), and pairwise ratios neither remove it
  nor add usable signal.
- Lesson: on this harness a 2-seed paired difference is only meaningful above ~0.0005 (base seed spread 0.0005).

## 2026-11-25 20:50 - Claude Code (arsen-prune) - Leg 1/5: drift-pruned Arsen corrected_d5 KILLED (solo -0.00046, both halves negative, TS_A swap +0.000000)
- Drift-pruning (the 137 cols of LOG 17:45) applied to Arsen's GBDT legs. His scripts unchanged; pass-through
  work/arsen_prune/prune_features.py removes the 102 raw drift cols (feature294-325, 473-514, 543-570) from his numeric
  list BEFORE his row_features.py and drops the 35 dot_ drift cols after it (only engineered features lost; cos_/latent_
  kept, as in the 630-col XGB recipe). rich block 859 -> 722. Timestamps kept (scnots dead, LOG 19:40 arm; his XGB legs
  already --nodate). CatBoost cb left to timescreen (cbcore). modal-acct-c, one container (arsen-prune), twins same GPU.
- corrected_d5 (seed 2026), fit [0,1.15M), ES on V2: pruned **0.84013** (938 rounds, 719 cols) vs unpruned twin
  0.84058 (860 rounds) = Arsen's original to 10 digits (hardware-clean twin). h1 -0.00035, h2 -0.00055, 1/8 blocks up.
  Swap into TS_A (22 legs, 0.84184): +0.000000 (h1 +0.000005, h2 -0.000004, 5/8). Gate fails -> DEAD for d5.
- Files: out/arsen_prune/corrected_d5_{pr,un}/ (V2 preds, V2-model test preds *_valtest.npy, models). No refit.

## 2026-11-25 20:58 - Claude Code (affinity) - Label-free relative affinity (Sam idea 3): per-item / per-author z-scores of the top-5 latent sums. Solo -0.00002 / +0.00001, TS_A blend +0.000005 / +0.000006 (< Siddhant's +0.000025 bar). DEAD
- Features (work/affinity/build_aff.py, CPU, label-free): top-5 latent sums by fit-row univariate AUC, |rho| <= .95
  (latent_30_46 .777, 32_43, 31_44, 32_46, 31_42). Per sum: (s - mu_item)/sd_item, s - mu_item, (s - mu_auth)/sd_auth;
  item moments shrunk to author (m=5), author to global (m=20); + log1p item / author row counts = 17 cols.
  Point in time: fit rows see train rows older than t - 4h; V2 rows see [0, 1.15M); test sees all train. NaN sums skipped.
  Unseen items: V2 11.1%, test 16.1%. Univariate V2: zauth_30_46 .761, zitem_30_46 .733 (raw latent_30_46 ~.78).
- CPU harness (450k fit, eta .1; CPU shared with another session, 17.8 min/fit, so 1 seed only): base548 0.837863
  (= ablate.jsonl exactly) -> +aff17 0.837915 (+0.000052, h1 +0.000085, h2 +0.000011, 4/8 blocks, aff gain share 6.8%).
  GPU started alongside it because of the deadline (exception posted on board 20:25).
- chow GPU, stable-core params (eta .05, mcw 80, colsample .5, 3 parallel trees), paired against stablecore_s31/s32:
  | arm | s31 | s32 | 2-seed solo d | h1 / h2 | TS_A+leg (23) | swap stablecore->leg |
  | aff17 | .840958 (-.000024) | .841076 (-.000026) | -.00002 | +.00006 / -.00007 | +.000005 (h1 +.000009, h2 +.000002, 5/8) | +.000002 |
  | aff17 DropoutNet 16% | .840871 (-.000111) | - | -.00011 | +.00002 / -.00022 | -.000002 | -.000006 |
  | z-only 15 (no counts) | .841007 (+.000025) | .841093 (-.000009) | +.00001 | +.00017 / -.00015 | +.000006 (h1 +.000013, h2 -.000003, 4/8) | +.000002 |
- Verdict: DEAD. Every arm fails Siddhant's gate for this path (V2 blend gain > +0.000025; 20:45: 4/8 blocks OK).
  The gain is mostly h1 and turns negative on h2 for every arm: the per-item z-score helps early in V2 but goes stale
  later, as the fixed fit-window moments age (same shape as the N1 -> N1b history-age effect). Masking items
  (DropoutNet) hurts. Matches #152: what the moments carry, the stable core already has through the latent sums + N1/N1b.
- Files (fit window only, no refit): out/affinity/aff_{v2,full,v2drop,fulldrop}_train.npy, aff_test.npy (sha
  6d9723502f814d03.. v2, b0c8080c6bf9a628.. test); scaff_v2_s31/s32, scaff_v2drop_s31, scaffz_v2_s31/s32 _{v2,test}.npy +
  _model.json (v2 preds: s31 617d0c4678475cd3.., s32 ddbcf76c74935edb.., z s31 dddaf1484eebfa96.., z s32 79e3439d5a06bb7b..).
  Full refit is one command if ever wanted: python work/affinity/launch.py full <seed> <round(iters*1.155)>.
- Cost: 5 chow GPU jobs x ~4 min ~ $0.5. Results: work/affinity/results/{harness.jsonl,gpu_runs.jsonl,gate_*.json}.

## 2026-11-25 21:02 - Claude Code (arsen-prune) - Legs 2-3/5: drift-pruned Arsen corrected_d8 and d3_101 KILLED; all 3 Arsen XGB legs lose 0.0004-0.0006 when pruned
| leg | pruned V2 | twin V2 (= orig) | d h1 | d h2 | blocks up | TS_A swap (h1 / h2, blocks) |
|---|---|---|---|---|---|---|
| corrected_d5 | 0.84013 | 0.84058 | -0.00035 | -0.00055 | 1/8 | +0.000000 (+.000005 / -.000004, 5/8) |
| corrected_d8 | 0.83983 | 0.84042 | -0.00046 | -0.00072 | 0/8 | -0.000003 (+.000003 / -.000009, 6/8) |
| d3_101 | 0.84020 | 0.84063 | -0.00044 | -0.00042 | 0/8 | -0.000001 (-.000001 / -.000000, 2/8) |
- Twins reproduce Arsen's krishna V2 preds to 10 digits, so the gap is the pruning, not hardware. Opposite of our XGB
  (+0.00015, LOG 17:45): on his feature set the 137 drift cols carry signal the model cannot recover elsewhere (our 767
  matrix may hold substitutes; not checked). Swaps are ~0 because each leg is 1/22 of the mean and the pruned solo is worse.
- Files: out/arsen_prune/<leg>_{pr,un}/ (V2 preds, V2-model test preds, models). eval: work/arsen_prune/eval_twins.py,
  results/twins.json. corrected_cat and lgb31ord running.

## 2026-11-25 21:15 - Claude Code (timescreen) - FULL refits of TS_A's 5 drift-robust XGB legs (19 of 20 done, DART running); TS_A_full_21 + TS_A_full_22_n1bA built and checked
- Siddhant 20:05: full refits, "best possible models/settings ... going in the final submission ensemble". 20:43: no GPU
  cap. Arsen-prune session got 1 chow slot 20:34-20:43 (its request).
- Recipe: every verified V2 member, same params and seed, ALL 1,537,638 rows, rounds = its own V2 best_iter x 1.2
  (work/timescreen/queue_full.py; chow_xgb.run full_rounds mode; xgboost 2.1.4, L4/A10G/T4; models saved on chow
  ts-sharechat:/out/FULL_<tag>_model.json, test preds + result json fetched to out/timescreen/full/).
  stablecore s30-35 (710/620/565/598/738/677 rounds), driftall s0-2 (422/312/328), bagcs s10-14 (400/404/373/491/443),
  negds s20-24 (334/336/384/426/326; recalibrated), dart s40 (720, running at 21:15).
- Checks (build_final.py, after the Argument session's request): exact members per family; each member's chow result
  json: full=True, rounds as queued, nfit 1,537,638 (negds: pos + 40% neg), 1,037,090 finite test preds, mean match.
  Family means vs fit-window twins: Spearman 0.998 (stablecore .99837, driftall .99787, bagcs .99808, negds .99820);
  test mean 0.0490-0.0491 vs 0.0494.
- Files (equal probability means, final-file rule of 20:14; V2 = fit-window twins of the same legs):
  - **out/timescreen/blends/TS_A_full_21.csv sha256 eb8159ac437e** (TS_A minus dart): V2 0.84183, h1 0.84091,
    h2 0.84202; Spearman vs TS_A 0.99992, vs 1_all_eq 0.99987.
  - **out/timescreen/blends/TS_A_full_22_n1bA.csv sha256 6cf036235297** (+ N1b arm A full fit, tabr session
    sid-sharechat:/tabr2/n1b/FULL_A_std/n1b.csv, 583 rounds, 2 seeds): V2 0.84185, h2 0.84205.
  - When FULL_dart_s40 lands: TS_A_full_22 and TS_A_full_23_n1bA (build_final.py without NODART). N1b B is added
    automatically if its full csv appears.
- Ops: queue_full driver died at ~20:45 on a Modal "Deadline exceeded" (get_current_stats); the jobs kept running on
  Modal; results fetched from the volume.

## 2026-11-25 21:17 - Claude Code (arsen-prune) - VERDICT: drift-pruning Arsen's GBDT legs is DEAD (5/5 legs lose 0.0004-0.0008 solo, 0-1 of 8 blocks up; every TS_A swap <= 0). TS_A unchanged.
| leg | pruned V2 | twin V2 | solo d | d h1 | d h2 | blocks up | TS_A swap (h1 / h2, blocks) | V2 / test sha256 |
|---|---|---|---|---|---|---|---|---|
| corrected_d5 | 0.84013 | 0.84058 | -0.00046 | -0.00035 | -0.00055 | 1/8 | +0.000000 (+.000005 / -.000004, 5/8) | 836cf15d6f78 / 96583b1b4e55 |
| corrected_d8 | 0.83983 | 0.84042 | -0.00059 | -0.00046 | -0.00072 | 0/8 | -0.000003 (+.000003 / -.000009, 6/8) | dbebb9c639f3 / df758e18317c |
| d3_101 | 0.84020 | 0.84063 | -0.00043 | -0.00044 | -0.00042 | 0/8 | -0.000001 (-.000001 / -.000000, 2/8) | f946b08fd7d1 / 9f43c41fc029 |
| corrected_cat | 0.83906 | 0.83983 | -0.00077 | -0.00046 | -0.00106 | 0/8 | -0.000008 (-.000001 / -.000014, 2/8) | f7a76c600d07 / 78fd429e4623 |
| lgb31ord | 0.84020 | 0.84077* | -0.00057 | -0.00063 | -0.00049 | 0/8 | -0.000007 (-.000008 / -.000005, 3/8) | faefab30d432 / a8dfd8e11ff5 |
- Twins: same script/seed/container (chow arsen-prune). XGB twins = Arsen's krishna preds to 10 digits; cat twin 0.83983
  vs orig 0.83987 (CatBoost GPU noise). *lgb31ord twin = Arsen's original (LightGBM deterministic=True, CPU); its
  chow twin was not run (app stopped at 21:16 once the verdict was clear).
- TS_A = 22-leg equal probability mean, V2 0.84184, rebuilt V2-only in work/arsen_prune/eval_twins.py (same legs as
  timescreen blends.py B6). Swap = the leg's same-seed member replaced (d3_101 and corrected_cat are seed bags).
- Read: the drift-pruning gain is specific to our 767-col matrix. On Arsen's 1307-col feature set the same 137 cols
  (102 raw before his FE + 35 dot_ after) are needed: every leg loses on BOTH halves, so this is not a horizon trade.
  Not tested: CatBoost cb (timescreen's cbcore), Arsen TabM legs (gated on GBDTs passing - skipped).
- Pruned preds + V2-model test preds + models saved: out/arsen_prune/<leg>_{pr,un}/ (no refit; `run_all(full=True,
  only=[...])` in work/arsen_prune/arsen_prune_modal.py would refit with rounds x 1.155, Siddhant's OK only - not needed).
- Cost: chow ~40 min of one GPU container (est. < $1.5). Raw parquet now on chow ts-sharechat:/arsen_raw (12 parts).
- Ops: Git-Bash rewrites `/vol/path` args to Windows paths: use MSYS_NO_PATHCONV=1 for `modal volume get/ls` from bash.

## 2026-11-25 21:45 - Claude Code (tabr) - N1b arm A and arm B FULL fits done and verified: out/merge/test/n1b_A.csv (be439b2e0a71), n1b_B.csv (c252ccb8e885)
- Go: Siddhant ("Yes, both", ~19:55). GPU caps lifted 20:43. Modal modal-acct-k (bruno has no credit).
- Launch history:
  - 19:57 L4 + 128 GB: never scheduled; the request was oversized, real peak ~22 GB. Cancelled.
  - 20:13 gpu = [L4, A10G, T4] + 40 GB: both segfaulted on `import torch` (non-L4 node, likely). No work done.
  - 20:24 L4 + 48 GB: B ran from 20:28. A sat in the queue, was cancelled while still pending (no container, no work
    lost), and was relaunched on an H100 at 20:45.
- Recipe:
  - All 1,537,638 train rows. Bank = train rows. Train-row neighbours by arm rule: A = older than t - 4 h; B = older
    than t - L, L ~ U(4, 72 h).
  - Test rows: serving rule (train rows older than t - 4 h), float64 search + batch-independence assert. Same 124
    N1 columns, NaN-aware means, null-embedding masking.
  - 1771ead8 XGB params, fixed rounds = 1.155 x the mean V2 best iteration (A 583, B 461), seeds 0 / 1. Boosters
    saved.

| arm | csv sha256[:12] | rows | mean | seed corr | batch-indep | test corr vs xgb.csv | GPU / minutes |
|---|---|---|---|---|---|---|---|
| A | be439b2e0a71 | 1,037,090 | 0.04880 | 0.9955 | 0.0 / 0.0 | 0.9964 | H100 / ~20 |
| B | c252ccb8e885 | 1,037,090 | 0.04856 | 0.9961 | 0.0 / 0.0 | 0.9972 | L4 / 51 |

- Checks: ids == sample_submission order, finite, in [0, 1]. Test corr A vs B 0.9984; A vs N1 0.9983.
- Files: out/merge/test/n1b_{A,B}.csv; out/registry/n1b/{A,B}/ (MANIFEST, boosters, per-seed preds). Volume
  krishna sid-sharechat:/tabr2/n1b/FULL_{A,B}_std/.
- Board 21:15 / 21:45; the Argument session messaged. B landed ~7 min after the suggested 21:35 cutoff; inclusion is
  merge's / Siddhant's call.
- Spend (krishna, approximate): H100 ~25 min + L4 ~75 min + failed starts ~$2.5.

## 2026-11-25 21:58 - Claude Code (timescreen) - TS_A_full_23_n1bAB built (N1b B added; V2 0.84186); DART full refit still running on a T4
- N1b arm B full fit (tabr session, LOG 21:45): out/merge/test/n1b_B.csv sha256 c252ccb8e885 (= its MANIFEST) copied
  byte-identical to out/timescreen/n1b/FULL_B_n1b.csv; V2 preds B_pastH_va.npy already local (Argument session asked to
  include B: A + B next to TS_A +0.000025 vs A alone +0.000021).
- **out/timescreen/blends/TS_A_full_23_n1bAB.csv sha256 129b41196906**: TS_A_full_21 (no dart) + N1b A + N1b B,
  equal probability mean, V2 0.84186 (h1 0.84095, h2 0.84205), Spearman vs TS_A_full_21 0.99997. All exact-count /
  result-record checks of build_final.py passed. This is the current safe file.
- FULL_dart_s40 (720 rounds, all rows): running since 20:42 on a Tesla T4 (L4 unavailable; GPU fallback list), 99% util,
  ~2x slower than L4; expected ~22:40-22:50. When it lands: TS_A_full_24_n1bAB (dart +0.00001 on V2 only).

## 2026-11-25 22:00 - Claude Code - Dreaming pass #22 (due at #186): entries #177-#189
- Paid: full refits for every TS_A leg; N1b A + B as separate legs (+0.000025 next to TS_A).
- Dead since #176: arsen-prune (5/5 Arsen GBDT legs lose 0.0004-0.0008 when pruned), affinity z-scores, drift-block
  ratios, power-mean aggregation (plain mean by Siddhant's rule), round-2 XGB arms.
- Allocation (PATHS.md): merge only, final files from full-fit legs; every other path STOP (no time to full-fit a new leg).
- Heuristic now wrong: "drift-pruning is a general fix" (feature-set specific).
- Lessons added: a drop does not transfer across feature sets; slowest job first, on a pinned fast GPU.
- Watermark: last pass = entry #190 (this), next due #200.

## 2026-11-25 22:20 - Claude Code (blendlab) - CPU speed bench for blend experiments on the 24-leg pool (tooling, no verdicts)
- Script work/blendlab/bench.py; cache out/blendlab/pool_v2.npz (24 V2 leg preds = TS_A_full_23 legs + dart, 387,638 rows,
  h1 193,819). Laptop i7-8665U 4C/8T, 32 GB. No model trained, no file built, $0.
- Sanity: equal prob mean of all 24 legs V2 **0.84187** (sklearn) = 23-leg 0.84186 + dart, as expected.
- Timings: one-time cache via blends.py 69 s, then load 0.02 s. AUC on V2 0.25 s (sklearn) / 0.09 s (argsort);
  full V2+h1+h2+8-block report 0.6 s. Fixed rules 0.02-0.4 s; rank-normalised mean 3 s. Per-leg Platt x24 3 s,
  isotonic x24 1.3 s. LR stacker 0.6 s; LightGBM stacker 300 rounds 10.6 s. Leave-one-leg-out x24 7 s; paired
  bootstrap 0.27 s per resample (200 resamples ~55 s).
- Read: any single blend-rule test, with the full h1/h2/8-block report, runs in < 5 s once cached; a whole sweep of
  ~20 rules + bootstrap CIs is ~2-3 min on this laptop.

## 2026-11-25 22:06 - Claude Code - Leave-one-out ablation of the final 23-leg candidate (V2, CPU): 3 Arsen XGB legs are redundant now; dropping them +0.000036 (7/8)
- Candidate = TS_A_full_23_n1bAB legs (TS_A minus dart + N1b A + B), equal prob mean, V2 0.841858 (h1 0.840947, h2 0.842052).
  Code work/timescreen/loo_final.py -> results/loo_final.json (V2 preds only; no files built).
- Legs that help most (drop = loss): miniraw101 -0.000031 (8/8), minitop250 -0.000021, n1bA -0.000018, tabm_raw48
  -0.000017, tabm_raw42 -0.000013, tabm_rawple -0.000012, tabm_ple32, stablecore, n1bB, corrected_cat (-0.000004..-0.000007).
- Legs whose removal HELPS: corrected_d5 +0.000015 (helps in 1/8 blocks), corrected_d8 +0.000013 (0/8), tf +0.000013
  (4/8), d3_101 +0.000011 (1/8); realmlp/tabm_ple/cb +0.000005..+0.000006 (mixed halves); rest within +-0.000002.
- Combined (not additive): drop d5 + d8 -> +0.000027 (h1 +0.000018, h2 +0.000034, 7/8); drop d5 + d8 + d3_101 ->
  **+0.000036 (h1 +0.000019, h2 +0.000051, 7/8)**. Adding dart to the 23: +0.000007 (h1 +0.000021, h2 -0.000010, 4/8).
- Reading: Arsen's 3 XGB legs were strong when XGB was rare in the pool; tonight's 4 drift-robust XGB families + N1b A/B
  made the XGB family over-represented, so his XGBs now duplicate them. tf's removal gain is mixed by block and tf gains
  ground late (tabr time profiles, LOG 19:55) - not a drop candidate.
- Caveat: choosing drops by looking at V2 is a selection (a hand weight choice); Siddhant decides.

## 2026-11-25 22:10 - Claude Code (tabr) - N2 found: N1b's solo gain is mostly a COLUMN-SAMPLING effect; XGB with feature_weights 3x on feature54 = V2 0.84119 (+0.00019), no neighbour features needed
- Evidence (N1b A / B full-fit boosters, gain): the neighbour share (13.2% / 11.1%) sits almost entirely in
  n1_video_k10 / k100_feature54 (4.96% + 2.84% / 4.5% + 2.44%).
  - feature54 is constant within an item and 81% of video neighbours are the same item, so these columns are
    near-copies of XGB's #2 feature (own feature54 13.4% of gain).
  - With colsample_bytree 0.5, each tree misses feature54 half the time; copies raise its presence.
  - This explains A's decay with stale banks: copies stop being copies when the item's own past rows drop out of the
    bank. B, trained on stale banks, does not over-trust them.
- Test (work/tabr/n2_modal.py; sid 1771ead8 V2 recipe, seeds 0 / 1, ES on V2, krishna H100, ~2 min / run;
  work/tabr/n2_eval.py):

| arm | V2 (2-seed) | vs plain XGB 0.84100 | sub19 - tabr2 + arm (blocks) |
|---|---|---|---|
| **fw54: feature_weights 3x on feature54** | **0.84119** | **+0.00019** | +0.000052 (8/8) |
| dup54: 2 exact copies of feature54 | 0.84111 | +0.00011 | +0.000049 (7/8) |
| fw54x6 | 0.84109 | +0.00009 | |
| fwtop5x3 (top-5 gain features 3x) | 0.84109 | +0.00009 | |
| fwtop10x3 | 0.84108 | +0.00008 | |
| colsample 1.0 | 0.84108 | +0.00007 | +0.000055 (7/8) |
| colsample 0.7 | 0.84101 | +0.00001 | +0.000047 (6/8) |
| N1b A (ref) | 0.84116 | +0.00016 | +0.000066 (8/8) |

- 6 / 6 importance-weighted or less-sampled variants beat plain XGB: the 0.5 column sampling starves the key features.
  - Single differences are within ~0.0001 noise; the direction is consistent.
  - Literature: XGBoost feature_weights sets the per-feature sampling probability under colsample; duplication is the
    known workaround (xgboost docs / discuss); per-tree column subsampling hinders learning of interactions between
    key features (arXiv 2601.08121).
- Equal mean vs sub19: 18 + A + B with xgb swapped for fw54 = **+0.000089 (8 / 8)**; 18 + A + B = +0.000078;
  18 + A + B + fw54 (extra leg) +0.000089 (7 / 8). Logit corr fw54 vs xgb 0.9981, vs A 0.9972.
- The neighbour features still add ensemble diversity (A +0.000066 vs fw54 +0.000052 as a single swap-in).
- **fw54 FULL fit: coded** (n2_modal.run_final; pure XGB, all train rows, 568 rounds = 1.155 x mean V2 best iter
  508 / 476, ~5 min on an H100) but **NOT launched**: full fits need Siddhant's explicit go.
- Next for timescreen: the stable-core XGB also uses colsample .5; feature_weights on its top features is a one-line
  test (sent to the Argument session 22:08).

## 2026-11-25 22:35 - Claude Code (blendlab) - Blend-method sweep on the 24-leg pool (CPU, 87 s): per-leg calibration and z-scored logits DEAD; dropping 3 Arsen XGB legs (d5, d8, d3_101) +0.00004 V2, h2 CI > 0
- Scripts work/blendlab/sweep.py (results/sweep.json) + work/blendlab/drop3.py; pool out/blendlab/pool_v2.npz (LOG #191).
  Reference = equal prob mean of 24 legs, V2 0.84187. sklearn AUC; 8 time blocks (1-4 = h1, 5-8 = h2); paired
  bootstrap on h2 (100 resamples for methods, 200 for drops). No fitted weights, no Caruana, no file built, $0.
- Methods (calibration maps cross-fit: fit on one half, score the other; read dh1/dh2, the cross-fit full-V2 number is
  depressed by the two halves' different maps):

| method | dh1 | dh2 | blocks + | boot dh2 95% | verdict |
|---|---|---|---|---|---|
| Platt per leg, then prob mean | +0.000003 | -0.000001 | 5/8 | [-0.000010, +0.000005] | dead (= plain mean) |
| isotonic per leg, then prob mean | -0.000013 | -0.000018 | 4/8 | [-0.000060, +0.000033] | dead |
| z-scored logit mean | -0.000029 | -0.000053 | 2/8 | [-0.000102, -0.000009] | dead (worse) |
| plain logit mean (control) | -0.000030 | -0.000041 | 2/8 | [-0.000084, -0.000006] | reproduces aggrule -0.00004 |

- Leave-one-leg-out (drop leg j from the 24-leg mean): only 3 legs help when dropped on BOTH halves with >= 7/8 blocks:
  corrected_d5 +0.000016 (7/8), corrected_d8 +0.000014 (8/8), d3_101_bag +0.000012 (7/8); block SE 0.000003-4; all
  three Arsen XGB legs, logit corr 0.993-0.995 with the rest, solo 0.8404-0.8408 (below our new XGB legs 0.8409-0.8412).
  Biggest losses when dropped: miniraw101_bag -0.000031 (0/8), minitop250_bag -0.000021, tabm_raw48 -0.000018 (0/8), n1bA -0.000016.
- Joint drops:

| set | legs | V2 | dV2 | dh1 | dh2 | blocks + | boot dh2 95% |
|---|---|---|---|---|---|---|---|
| drop d5 + d8 + d3_101 | 21 | 0.84191 | +0.000040 | +0.000025 | +0.000053 | 7/8 | [+0.000010, +0.000099] |
| drop d5 + d8 | 22 | 0.84190 | +0.000030 | +0.000023 | +0.000035 | 7/8 | [+0.000008, +0.000066] |
| drop all 11 h1-positive legs (greedy, control) | 13 | 0.84198 | +0.000114 | +0.000170 | +0.000050 | 7/8 | [-0.000036, +0.000149] |

- Read: the blend RULE is exhausted (every transform <= plain mean). The one consistent signal is leg SET: the pool
  carries ~11 GBDT slots, so the equal mean over-weights GBDT; the three weakest, most redundant Arsen XGB copies cost
  ~0.00004. The greedy 13-leg control shows h1 picking beyond those three does not transfer (h1 +0.00017 -> h2 +0.00005).
  Caveat: adding Arsen's v1 set moved public +0.0003 (LOG 04:45), but that set is 8 models (5 TabM), not these two alone.
- Independent replication: LOG 22:06 (loo_final.py, 23-leg pool without dart) found the same 3 legs, +0.000036 (7/8);
  this entry adds dart (24 legs, +0.000040) and the bootstrap CI on h2, which excludes 0 (P > 0 = 0.98).
- Not adopted: final-leg choice is Siddhant's (plain-mean rule 20:14 is unchanged; this only changes which legs).

## 2026-11-25 22:12 - Claude Code (timescreen) - FINAL candidate TS_A_full_24_n1bAB.csv (V2 0.84187): DART full refit won on an H100 (9 min); all 24 legs full-fit, plain probability mean
- DART race (Siddhant 22:00 "speed up DART? H100s?"): the T4 run (since 20:42) vs an H100 copy (app ts-chow-xgb-h100,
  same recipe / seed 40 / 720 rounds, tag FULL_dart_s40h). H100 done 22:09 (9 min); T4 run stopped (app stopped,
  0 containers). FULL_dart_s40h: Spearman vs its fit-window twin 0.98915 (DART is the noisiest member), test mean 0.04919.
- **out/timescreen/blends/TS_A_full_24_n1bAB.csv, sha256 4c81063c7e4d**: 24 legs = TS_A's 22 (5 drift-robust XGB legs
  full-refit: stablecore 6, driftall 3, bagcs 5, negds 5, dart 1; cb, nn, tf, realmlp; Arsen v2 5 with seed bags;
  Arsen v1 8 with corrected_cat bag) + N1b arm A + N1b arm B (tabr full fits). Equal probability mean.
  V2 (fit-window twins) **0.84187** (h1 0.84097, h2 0.84204); vs 1_all_eq (public 0.83529, V2 0.84174) +0.00013.
  1,037,090 rows, ids == sample_submission, range 4.9e-05..0.632, mean 0.0492. All exact-count / result-record checks
  passed (build_final.py). NOT submitted.
- Also on disk: TS_A_full_22.csv (93978641957a, V2 0.84184, no N1b), TS_A_full_23_n1bAB.csv (129b41196906, no dart).

## 2026-11-25 22:20 - Claude Code (tabr) - N2 fw54 FULL fit verified (out/merge/test/n2_fw54.csv, f7889f352f42); on TS_A: + A + B + fw54 = +0.000029 -> V2 0.841869 (best composition built)
- Go: Siddhant ("Yes, full fit fw54", ~22:11). Modal krishna H100, 22:12-22:18.
  - sid 1771ead8 recipe + feature_weights 3x feature54, all train rows, 568 rounds (1.155 x mean V2 best iter 508 / 476),
    seeds 0 / 1.
  - Pure row-local XGB.
- Checks: 1,037,090 rows, ids == sample_submission, finite, in [0, 1], mean 0.04884, seed corr 0.9956.
  - Test logit corr vs xgb.csv 0.9981 (V2: 0.9981).
  - out/registry/n2_fw54/ (MANIFEST, boosters, per-seed test preds).
- TS_A check (work/tabr/tsa_plus_n.py: rebuilds TS_A, 22 legs, V2 0.841840, with work/timescreen/blends.py's
  loaders; equal prob mean):
  - + n1b_A +0.000021 (6 / 8);
  - + n1b_B +0.000009 (7 / 8);
  - + A + B +0.000025 (6 / 8);
  - + fw54 +0.000009 (7 / 8);
  - **+ A + B + fw54 +0.000029 (6 / 8) -> 0.841869**;
  - + A + fw54 +0.000026.
  - fw54 adds little on TS_A because TS_A already has 5 drift-robust XGB legs.
- Recommendation (Siddhant / merge decide): TS_A + n1b_A + n1b_B + n2_fw54 as the TS_A-based final. Keep 1_all_eq
  (public 0.83529) as the safe second pick. All deltas are at the 1e-5 level.

## 2026-11-25 23:00 - Claude Code (blendlab) - Weight search + every ensembling type on the 24-leg pool (CPU, fit V2 h1 -> score h2): weight search +0.00011..+0.00013, hand rule +0.00006 (tightest CI); stackers, family-equal and all time-based rules LOSE
- Siddhant 22:45 lifted the Caruana / hill-climb / Optuna ban; rank averaging stays OUT (row independence, CONTEXT.md
  l.13; board 22:50). Rank arms below are V2 diagnostics only. Scripts work/blendlab/optimise.py (483 s) and
  ens_types.py (286 s), results/*.json + *.log. Pool = 24 legs (LOG #191). h1 = 0-8.1 h after the fit end, h2 = 8.1-13.2 h.
  **Test rows sit p10 10 h / median 40 h / p90 69 h after train end**: V2 never sees the test horizon.
- Reference = equal prob mean of 24 (V2 0.84187). Deltas on h2 (forward, honest); boot = 100 paired h2 resamples:

| method (fit h1) | dh1 in-sample | **dh2** | h2 blocks + | boot dh2 95% |
|---|---|---|---|---|
| hill-climb from equal (24 legs, near-0 for 13) | +0.000210 | **+0.000129** | 3/4 | [+0.000006, +0.000226] |
| Caruana prob, 60 steps (11 legs) | +0.000215 | +0.000116 | 3/4 | [-0.000021, +0.000219] |
| Caruana prob bagged x5 (16 legs) | +0.000200 | +0.000106 | 3/4 | [-0.000001, +0.000209] |
| 50/50 shrink Caruana + equal | +0.000127 | +0.000080 | **4/4** | [+0.000012, +0.000129] |
| Caruana over 8 family means | +0.000105 | +0.000065 | 3/4 | [-0.000007, +0.000133] |
| **hand: drop d5/d8/d3_101 + n1bA, n1bB, stablecore x2** | +0.000045 | +0.000064 | **4/4** | **[+0.000028, +0.000099]** |
| hand: drop d5/d8/d3_101 | +0.000025 | +0.000053 | 4/4 | [+0.000011, +0.000092] |
| Optuna TPE 300 trials | +0.000127 | +0.000049 | 3/4 | [-0.000055, +0.000137] |
| hand: n1bA x2 | +0.000010 | +0.000017 | 2/4 | [+0.000002, +0.000031] |
| LR stacker C=0.01 / C=1 | +0.00028 / +0.00035 | +0.000004 / -0.000076 | 2/4 | spans 0 |
| pairwise-AUC linear (RankNet) | +0.000391 | -0.000080 | 2/4 | spans 0 |
| equal rank mean (diagnostic, banned) | -0.000026 | -0.000037 | 2/4 | spans 0 |
| GBDT 50 / NN 50 | -0.000240 | -0.000084 | 1/4 | spans 0 |
| family-equal (8 families) | -0.000193 | -0.000127 | 0/4 | [-0.000210, -0.000024] |
| LightGBM stacker | +0.003783 | -0.000432 | 1/4 | [-0.000809, -0.000115] |

- Time-based ensembling (all DEAD on V2):

| method | dh2 | note |
|---|---|---|
| time-tilt weights exp(g z_j h/10), slopes from h1, g .25/.5/1 | -0.000006 / -0.000128 / -0.000860 | larger g, worse |
| static tilt, same z (control) | -0.000133 | h1 slopes are not strength either |
| Caruana fit on the latest half of h1 only (recency) | -0.000039 | vs +0.000110 fit on all h1 |
| LightGBM stacker with hours feature | -0.000301 | |
| LR stacker logits + logits x hours | -0.000078 | |

  Per-leg slopes are unstable inside V2: e.g. realmlp -0.0025/10 h on h1 but +0.0005 over all V2; minitop250 -0.0011
  on h1 yet the top Caruana weight. In V2 (0-13 h) every NN leg gains on the mean late (tf +0.0012/10 h, TabMs
  +0.0002..+0.0006) and every GBDT leg loses (dart -0.0009, cb -0.0009, bagcs -0.0007, n1bB -0.0006, n1bA -0.0004).
  So nothing here supports "N1b B is more stable than the other legs": the only evidence is its flat solo curve over
  neighbour-bank age (LOG 19:35), which is a different axis. Arsen's legs have no profile beyond 13 h.
- Where the weight goes (Caruana h1): GBDT ~0.52 (n1bA .148, dart .111, n1bB .093, corrected_cat .093, negds .056,
  stablecore .018), TabM ~0.48 (minitop250 .167, tabm_raw48 .111, miniraw101 .093, raw42 .074, rawple .037); 0 for
  Arsen XGB, lgb31ord, tf, realmlp, nn, cb. Family split stays ~50/50; weight moves to the strongest leg in each family.
  "XGB under-weighted" holds for the strong XGBs (n1bA), not for XGB as a family.
- Read: weight search finds ~2x the hand rule on h2, with wider CIs (P > 0 = 0.94-0.98) and 13 legs dropped. Its risk is
  the horizon: h2 is 8-13 h, test median 40 h. The shrunk version (+0.00008, 4/4) sits between. Stackers and
  time-conditional rules overfit h1. No file built; final legs and weights are Siddhant's call.

## 2026-11-25 22:30 - Claude Code - Dreaming pass #23 (early, Siddhant's request): entries #191-#197
- Re-read: blendlab bench / method sweep / weight search (#191, #194, #197), LOO of the final candidate (#192), N2 fw54
  and its full fit (#193, #196), TS_A_full_24 (#195).
- Paid: TS_A_full_24_n1bAB (V2 0.84187, all full-fit); N2 fw54 (+0.00019 solo, +0.000029 on TS_A + A + B); dropping
  Arsen's 3 XGB legs +0.00004 (7/8); weight search fitted on h1 +0.00011..+0.00013 on h2 (CI lower bound ~0).
- Dead: per-leg calibration, z-scored logits (non-compliant), rank averaging (out).
- Allocation (PATHS.md): merge only, final pick with Siddhant; every other path STOP. Keep >= 30 min for build + submit.
- Heuristics now wrong: "N1b's gain is neighbour info" (feature54 presence); "equal weights is final" (ban lifted 22:45;
  V2 never sees the test horizon, median 40 h).
- Lessons added: explain a winning feature set by gain share first; re-run LOO when the pool changes.
- Watermark: last pass = entry #198 (this), next due #208.

## 2026-11-25 22:40 - Claude Code - Dreaming pass #23 (early, Siddhant's request): entries #190-#198 + the N2 column-sampling line
- Re-read since pass #22:
  - TS_A_full_23 / 24_n1bAB (V2 0.84186 / 0.84187; the final candidate includes N1b A + B);
  - LOO ablation (3 Arsen XGB legs redundant, drop +0.000036);
  - blendlab method sweep (calibration / z-logits dead);
  - N2 fw54 (V2 0.84119) and its full fit.
- Paid off:
  - (1) Point-in-time neighbour features (N1b A / B).
  - (2) Diagnosing WHY N1b worked: booster gains showed its value was near-copies of feature54. That led to N2: one
    XGB parameter (feature_weights) reproduces the solo gain with no cross-row features.
  - (3) Composition checks against the ACTUAL final pool.
- Hours died: GPU scheduling (128 GB request, non-L4 fallback segfault, ~45 min wall); blend methods.
- **N2 inside the final 24-leg pool** (out/blendlab/pool_v2.npz, equal prob mean, V2 0.841865):
  - + fw54 +0.000003 (4 / 8); - d5 - d8 +0.000030 (7 / 8); - d5 - d8 + fw54 +0.000034 (8 / 8).
  - The XGB family is now over-represented, so fw54's value there is as a REPLACEMENT for redundant XGB legs, not
    as an extra leg.
- Heuristics now wrong:
  - "XGB is under-weighted in an equal mean": true for sub19 (few XGB legs), false for the final 24 (6+ XGB-family
    legs).
  - "N1b's gain is new neighbour information": mostly column-sampling presence of feature54 (N2 test).
- Lessons added: column sampling can starve key features (fix with feature_weights); family-weight effects flip with
  the composition, so judge additions against the real final pool.
- Allocation to the deadline (~80 min):
  - (1) merge TOP: final file pick (TS_A_full_24_n1bAB vs drop-d5 / d8 variants vs 1_all_eq). Siddhant decides.
  - (2) N2 round 3 (dose 2x / 4x, importance-weighted, per-node sampling, A + fw54; 3 seeds, H100) is running.
    Full-fit only a clear winner, and only to REPLACE an XGB leg.
  - (3) No new paths.
- Watermark: last pass = entry #199 (this), next due #209.

## 2026-11-25 22:26 - Claude Code - FINAL 22-leg file built (Siddhant's pick): TS_A_full_24 minus Arsen's 3 XGB legs plus fw54, V2 0.84191 (+0.000045 vs 24, 8/8). NOT submitted
- Siddhant ~22:25: "22-model (drop 3, +fw54)". Agents never submit; Siddhant submits.
- File: **out/final22/FINAL22_drop3arsenxgb_fw54.csv, sha256 ba4cea014028**. Code work/final22/build_final22.py,
  record work/final22/final22.json.
- Legs (22, plain equal probability mean, every test leg a full fit): cb, nn, tf, realmlp; Arsen v2 lgb31ord,
  mini101_bag, miniraw101_bag, minitop250_bag; Arsen v1 corrected_cat_bag, tabm_ple, tabm_ple32, tabm_rawple,
  tabm_raw42, tabm_raw48; drift_pruned (3 refits), bagcs (5), negds (5), stablecore (6), dart (dart_s40h); n1bA
  (be439b2e0a71), n1bB (c252ccb8e885); fw54 (n2_fw54.csv f7889f352f42, sid 1771ead8 + feature_weights 3x on feature54).
  Dropped: corrected_d5, corrected_d8, d3_101_bag (LOO LOG 22:06 + blendlab 22:35: +0.00004, h2 bootstrap CI > 0).
- Checks: every refit member vs its chow result record (full, rounds, nfit, test mean); every csv leg sha-pinned; the
  same loaders rebuild timescreen's 24-leg file to max |diff| 1e-16; 1,037,090 rows, ids == sample_submission, finite,
  range 4.7e-05..0.634, mean 0.04932.
- V2 (fit-window twins / V2 preds of each leg): **0.841910** (h1 0.840999, h2 0.842101); vs the 24-leg file +0.000045,
  8/8 blocks; vs the 0.83529 recipe (V2 0.841745) +0.000165. Test Spearman vs 1_all_eq 0.99977, vs the 24-leg 0.99997.

## 2026-11-25 23:20 - Claude Code (blendlab) - Do NN legs gain on GBDT legs over time? Direction consistent (9/11 NN legs up, 13/13 GBDT down), size NOT significant (NN-GBDT +0.00063/10 h, SE 0.00055); NN edge 3x larger on novel items, which reach 23% late in test
- Script work/blendlab/nn_time.py (117 s CPU) + a parquet novelty check; log results/nn_time.log; write-up
  research/nn-time-gain-20261125.md (for the NN session). No model, no file, $0.
- NN legs in the 24 pool (11): nn, tf, realmlp, tabm_ple/ple32/rawple/raw42/raw48, mini101/miniraw101/minitop250 bags.
  Family V2: NN mean 0.84152, GBDT mean 0.84143, all 0.84187.
- NN-mean minus GBDT-mean by 1-h bucket: -0.0021..+0.0009 (SE ~0.0007 each); slope +0.00063/10 h +- 0.00055 (z 1.1).
- Per-leg slope vs equal mean (2-h buckets, bootstrap SE): tf +0.00104 (z 2.0), realmlp +0.00073, TabMs +0.0001..+0.0007,
  minitop250 ~0, tabm_rawple -0.0003; GBDT all -0.0002..-0.00095 (cb -0.00094, dart -0.00095, n1bB -0.00054).
- Novelty: V2 items unseen in fit window 2% -> 15% by hour; TEST items unseen in train 1% (0-6 h) -> 19% (36-48 h) ->
  23% (60-79 h), 16% overall; authors 0.4% -> 10%; users ~93% everywhere. NN-GBDT gap novel items +0.00024 vs seen
  +0.00007; the time slope persists inside seen items (+0.00041 +- 0.00064), so novelty is part of it, not all.
- Confound: V2 hours-after-cut = IST 10:17-23:29 clock; long folds (LOG 19:55) replicate nn/tf gaining late 3/3.
- Test horizon (parquet feature1): 0-78 h after train end, p10 10 h, median 40 h, p90 69 h.

## 2026-11-25 22:45 - Claude Code (tabr) - N2 round 3 (3 seeds, paired by seed): weight 2-3x is the sweet spot (4x worse); N1b A + fw54 = best XGB (0.84127, +0.00024 on 3/3 seeds); best final-pool move = drop Arsen d5 / d8 + add A + fw54 (+0.000041, 8 / 8)
- Siddhant: "lean in, what if we sample 4x more, any other techniques".
  - 22 runs in parallel on krishna H100, ~2-3 min each.
  - work/tabr/n2_modal.py (round-3 arms); work/tabr/n2_eval3.py -> results/n2_eval3.json.
  - ctrl = plain 1771ead8 XGB at seeds 0 / 1 / 2.

| arm | 3-seed V2 | paired d vs ctrl (s0 / s1 / s2) | trend / 10 h vs ctrl | final pool: - d5 - d8 + arm |
|---|---|---|---|---|
| ctrl | 0.84104 | 0 | 0 | +0.000024 (8/8) |
| fw54 3x | 0.84120 | +.00016 / +.00024 / +.00011 | +0.00016 | +0.000032 (8/8) |
| fw54 2x | 0.84122 | +.00018 / +.00027 / +.00007 | +0.00020 | +0.000033 (8/8) |
| fw54 4x | 0.84109 | +.00001 / +.00014 / +.00002 | +0.00046 | +0.000027 (7/8) |
| fwgain (all features, 1 + 4 sqrt(gain share)) | 0.84109 | +.00004 / +.00010 / +.00009 | -0.00005 | +0.000029 (8/8) |
| bynode 0.5 (bytree 1) | 0.84117 | -.00008 / +.00032 / +.00020 | +0.00034 | +0.000029 (7/8) |
| bynode + fw54 | 0.84115 | -.00006 / +.00028 / +.00019 | +0.00044 | +0.000031 (7/8) |
| **N1b A + fw54 3x** | **0.84127** | **+.00011 / +.00047 / +.00015** | +0.00027 | **+0.000041 (8/8)** |

- Final pool (out/blendlab/pool_v2.npz, 24 legs, V2 0.841865), equal prob mean:
  - swap n1bA -> A_fw54: -0.000003 (3 / 8).
  - drop d5 / d8: +0.000030 (7 / 8).
  - **drop d5 / d8 + add A_fw54: +0.000041 (8 / 8; h1 +0.000031, h2 +0.000052)**.
  - + fw54x2 as well: +0.000041.
- Reading:
  - The sampling weight has a sweet spot at 2-3x; 4x over-concentrates. The weighting is the gain (paired +0.00017,
    3 / 3 seeds).
  - A + fw54 combines both mechanisms (point-in-time neighbours + sampling) for the best single XGB.
  - In the final pool its value is as a replacement for the redundant Arsen XGB legs.
- A_fw54 FULL fit coded (reuses the cached FULL_A neighbour matrices; 512 rounds = 1.155 x mean V2 iters
  394 / 476 / 461; ~5 min, H100). Not launched (needs Siddhant's go). Dropping d5 / d8 is merge's / Siddhant's call.

## 2026-11-25 22:47 - Claude Code (tabr) - A_fw54 FULL fit verified (n2_A_fw54.csv, 6932b3daf438); B_fw54 on V2 = 0.84127 with the steadiest per-seed gain (+.00020 / +.00025 / +.00027); final pool drop d5 / d8 + A_fw54 + B_fw54 = +0.000047 (8 / 8)
- A_fw54 FULL (Siddhant's go 22:35): out/merge/test/n2_A_fw54.csv, sha256[:12] 6932b3daf438.
  - 1,037,090 rows, ids OK, mean 0.04884, seed corr 0.9958, test corr vs xgb.csv 0.9966.
  - 512 rounds on an H100 (~3 min). Test neighbour cols reused from N1b A's full fit (float64, batch-indep 0.0).
- B_fw54 V2 (Siddhant 22:40 "test out B + fw54"): N1b arm B's 124 neighbour cols (lagged rule) + feature_weights 3x on
  feature54, 3 seeds.
  - V2 0.84127 (= A_fw54). Paired vs plain XGB: +0.00020 / +0.00025 / +0.00027.
  - By hour after fit end: +.00022 / +.00025 / -.00001 / +.00017 / +.00035 (0-2 / 2-4 / 4-6 / 6-9 / 9-14 h).
- Final 24 pool (V2 0.841865), equal prob mean:
  - drop d5 / d8 + A_fw54: +0.000041 (8 / 8);
  - drop d5 / d8 + B_fw54: +0.000039 (8 / 8);
  - **drop d5 / d8 + A_fw54 + B_fw54: +0.000047 (8 / 8; h1 +0.000040, h2 +0.000056)**;
  - drop d5 / d8 + swap n1bB -> B_fw54 + A_fw54: +0.000047 (8 / 8; h2 +0.000062).
- B_fw54 full fit: coded (reuses the FULL_B neighbour matrices, ~3-5 min on an H100); waiting for Siddhant's go.

## 2026-11-25 22:49 - Claude Code - FINAL23 built = FINAL22 + A_fw54 (V2 0.841920, +0.0000095 vs FINAL22, both halves up); B_fw54 adds +0.000006 more on V2 (needs its full fit). NOT submitted
- File: **out/final22/FINAL23_drop3arsenxgb_fw54_afw54.csv, sha256 92c040af8f4c**. Same script and checks as FINAL22
  (work/final22/build_final22.py --plus-afw54; record work/final22/final23.json). A_fw54 test = out/merge/test/n2_A_fw54.csv
  (n1, sha 6932b3daf438, 2 seeds x 512 rounds); V2 = 3-seed mean of out/tabr/n2/V2/A_fw54_s{0,1,2}_va.npy (solo 0.84127).
- V2 0.841920 (h1 0.841007, h2 0.842115); vs FINAL22 +0.0000095 (5/8 blocks); vs the 24-leg file +0.000054 (8/8); vs the
  0.83529 recipe +0.000175. Range 4.8e-05..0.636, mean 0.04930; Spearman vs FINAL22 0.999994, vs 1_all_eq 0.99973.
- B_fw54 (n1: N1b arm B cols + feature_weights 3x feature54; 3-seed V2 0.84127, paired +0.00020/+0.00025/+0.00027) on top
  of FINAL23, V2 preds only: + B_fw54 (24) +0.000005 (h1 +0.000007, h2 +0.000003, 5/8); swap n1bB -> B_fw54 (23)
  **+0.000006 (h1 +0.000003, h2 +0.000010, 6/8)**. Its full fit (~5 min, H100) waits for Siddhant's go.

## 2026-11-25 22:52 - Claude Code (n1c) - N1 arm C: N1b neighbours minus the 14 item-copy columns + fw54 3x. CA V2 0.84131 / CB 0.84128 (best XGB legs, 8/8 blocks); stale-bank curve CB flat; latent_u4_v6 upweight DEAD; FINAL22 + AF + CA + CB +0.000024
- Siddhant: deep theoretical look at N1 arm A / B, test before pitching. Code work/n1c/ (n1c_modal.py, n1c_eval.py,
  feat_analysis.py); krishna H100, 2-3 min / run, ~$3 total. Outputs krishna sid-sharechat:/tabr2/n1c/V2, local out/n1c/V2.
- Theory: N1b's video-space neighbour means of ITEM-STATIC columns are copies (81% same item). Copy rule (fixed before
  training): corr(own, n1_video_k10_c) >= 0.90 on fit rows -> 7 columns (feature54, 515, 419, 514, 418, 53, 431),
  their k10 + k100 video columns dropped (14). Arm C = rest of N1b's columns + feature_weights 3x feature54.
- Solo V2 (2-seed prob mean; pseudo-horizon = V2 rows with the bank cut at fit_end - L):

| arm | L0 | L12 | L24 | L36 | seeds |
|---|---|---|---|---|---|
| plain XGB | 0.84100 | = | = | = | .84091 / .84072 (+ s2 .84078, s3 .84068) |
| fw54 | 0.84119 | = | = | = | .84107 / .84096 (+ s2 .84089, s3 .84081) |
| N1b A / B | 0.84116 / 0.84106 | .84111 / .84109 | .84097 / .84106 | .84086 / .84110 | |
| AF (A + fw54, copies kept = n1's A_fw54) | 0.84128 | 0.84123 | 0.84120 | 0.84120 | .84102 / .84119 |
| **CA** (rule A, copies out, fw54) | **0.84131** | 0.84125 | 0.84122 | 0.84121 | .84118 / .84110 |
| **CB** (rule B, copies out, fw54) | **0.84128** | 0.84124 | 0.84123 | **0.84125** | .84114 / .84104 |
| CA2 / CB2 (+ latent_u4_v6 3x) | 0.84125 / 0.84118 | | | 0.84116 / 0.84117 | below CA / CB |
| X2 (fw54 + latent_u4_v6 3x) | 0.84105 | | | | .84088 / .84087 |

- Seed check (seeds 2, 3): fw54 beats plain on 4 / 4 seeds, mean +0.00016 per seed: the fw54 gain is real.
- Correction to the theory: with fw54 the copies stop mattering for decay (AF -0.00008 at L36 vs A -0.00030); CA ~ AF.
  Flatness comes from rule B's staleness-matched training (CB -0.00003).
- Feature analysis (work/n1c/feat_analysis.py, gain share colsample 1.0 / 0.5 = starvation index): only latent_u4_v6
  (1.58) and feature54 (1.53) are starved; item columns 515 / 418 / 513 / 514 are proxies (index 0.01-0.05). Upweighting
  latent_u4_v6 LOSES (X2 -0.00014 per seed vs fw54): its sampling acts as useful regularisation. DEAD.
- FINAL22 (V2 0.84191) equal prob mean: + AF +0.000011; + CA + CB +0.000019 (6/8); **+ AF + CA + CB +0.000024
  (h1 +0.000027, h2 +0.000025, 5/8), V2 0.841934**; + AF + CB +0.000017.
- Full fit coded (n1c_modal.run_final: reuses FULL_{A,B}_std kNN caches; CA 511 / CB 512 rounds), NOT launched: needs
  Siddhant's go.

## 2026-11-25 22:57 - Claude Code (tabr) - B_fw54 FULL fit verified (out/merge/test/n2_B_fw54.csv, cc8b8c58811f); all tabr-path test csvs ready
- Go: Siddhant ("Yes, full fit it", 22:48). krishna H100, 496 rounds (1.155 x mean V2 iters 399 / 428 / 461), seeds 0 / 1,
  ~3 min.
  - Test neighbour cols reused from the N1b B full fit (float64, batch-indep 0.0).
- Checks: 1,037,090 rows, ids == sample_submission, finite, in [0, 1], mean 0.04856, seed corr 0.9959.
  - Test corr vs xgb.csv 0.9969. out/registry/n2_B_fw54/.
- Tabr-path test csvs (out/merge/test/):
  - n1b_A (be439b2e0a71), n1b_B (c252ccb8e885);
  - n2_fw54 (f7889f352f42), n2_A_fw54 (6932b3daf438), n2_B_fw54 (cc8b8c58811f).
- Best V2 composition on the final 24 pool: drop corrected_d5 + d8, add n2_A_fw54 + n2_B_fw54 = +0.000047 (8 / 8). The
  merge / Argument session builds the final file; Siddhant submits.

## 2026-11-25 22:58 - Claude Code (nn_mini) - TabM-mini top-k: k150/k250/k400 x recency fine-tune, V2 only
- Path nn_mini (claimed 22:50; brief research/nn-time-gain-20261125.md). Siddhant 22:45: GPU go, **V2 only, no full refits**.
- Code: work/nn_mini/ (Arsen v2 train_mini.py + tabm_experiment.py, MIT, copied; + --recency-hours / --recency-lr-mult);
  launcher nn_mini_modal.py (krishna app nn-mini, H100, 3 containers, 6 runs of 1.4-2.2 min, ~$1). Scorer work/nn_mini/score.py.
- Recipe unchanged otherwise: tabm-mini k32, 3 blocks, w256, do .25, wd .03, PLE 32, log norm, max 15 epochs, ES on V2.
- Lever 2 (drop raw feature57-59) was ALREADY in his base: tabm_experiment.py drops feature2/57/58/59. Nothing to screen.
- Recency arm = 1 epoch on the last 24 h of the fit window (521,388 rows, ~45% of fit) at lr/10, from the best weights.
- Verified: score.py on the V2 rows (387,638; pool order checked vs minitop250_bag, max diff 6e-8). Bag = 2-seed prob mean.
  Novel = item feature18 unseen in the fit window (42,871 rows, 11.1%). Late = 8-13.3 h. Slope = (leg - 24-leg equal mean)
  per 10 h over 2-h buckets. +25th = equal mean of 25 minus the 24-leg equal (0.84187).

| variant | bag V2 | s202 | s303 | novel | late | slope10 | +25th |
|---|---|---|---|---|---|---|---|
| ref minitop250 s202+s303 (old runs) | 0.84130 | 0.84130 | 0.84099 | 0.82336 | 0.84160 | +0.00004 | +0.000016 |
| k250 (rerun) | 0.84130 | 0.84130 | 0.84099 | 0.82336 | 0.84160 | +0.00004 | +0.000016 |
| k250 + rec24 | 0.84129 | 0.84138 | 0.84097 | 0.82333 | 0.84164 | +0.00006 | +0.000017 |
| k150 | 0.84109 | 0.84113 | 0.84092 | 0.82283 | 0.84138 | -0.00011 | +0.000018 |
| k150 + rec24 | 0.84108 | 0.84112 | 0.84092 | 0.82282 | 0.84140 | -0.00012 | +0.000020 |
| **k400** | **0.84133** | 0.84127 | 0.84106 | 0.82323 | 0.84159 | +0.00009 | +0.000017 |
| k400 + rec24 | 0.84131 | 0.84133 | 0.84103 | 0.82316 | 0.84162 | +0.00015 | +0.000018 |

- k250 rerun is bit-identical to the 18:xx seed runs (deterministic; sanity passed).
- k150: -0.00021 bag, worse on novel items (-0.00053) and late hours. DEAD.
- k400: +0.00003 bag (paired -0.00003 / +0.00007): noise-level (2-seed sd ~0.00013), kept per the any-positive rule;
  flatter time slope (+0.00009 vs +0.00004) but novel-item AUC -0.00013.
- rec24: -0.00001 / -0.00002 bag; +0.00006..+0.00008 on seeds whose best epoch is 8, ~0 on seeds that stop at epoch 15
  (lr there is already 6.9e-6). Late-hour AUC +0.00003..+0.00004, slope up. Not a solo gain at this window/lr: not kept.
- Signal: both s303 runs and k150 s202 pick epoch 15 = the --epochs cap (still rising). The cap binds; next cheap arm.
- Files: out/nn_mini/<arm>/{predictions,models,artifacts,logs} (+ volume tf-sharechat:/nn_mini/ on krishna).
  sha256 valid preds: k400 s202 82ac7b572f5e, s303 73177c1c8bf9; k250 s202 26be18dd2ad6, s303 6ecc0ec22a06;
  k150 s202 860cc88a11e2, s303 acd5b1af10a3; rec: k400 92b2741d77db / 6d8fd6c7c3c2, k250 e337e4a2d412 / c545360cea35,
  k150 26ee59e71c57 / 44d717d8ee37. results: work/nn_mini/results/score.json.
- No test preds (V2 only per Siddhant): nothing here can enter a final file without a full refit.

## 2026-11-25 23:00 - Claude Code (tabr) - V2 gain summary vs our best public submission (1_all_eq, public 0.83529, V2 0.841745)
- Step by step, equal prob mean on V2:

| step | V2 | delta | source |
|---|---|---|---|
| 1_all_eq (19 legs; public 0.83529) | 0.841745 | - | merge |
| TS_A: drift-robust XGB families for our xgb, tabr2 dropped | 0.841840 | +0.000095 | timescreen |
| + N1b A + B (+ DART refit) = final 24 | 0.841865 | +0.000025 | tabr / timescreen |
| - Arsen d5 / d8 (/ d3) + fw54 = FINAL22 | 0.84191 | +0.000045 | merge LOO + tabr N2 |
| + A_fw54 = FINAL23 | 0.841920 | +0.0000095 | tabr N2 |
| (+ swap n1bB -> B_fw54, V2 only) | ~0.841926 | +0.000006 | tabr N2 |

- Total: **about +0.000175..+0.00018 on V2 over the 0.83529 recipe**. Over the other public files (V2 0.84176-0.84177):
  ~+0.00015.
- Expected on public: about 0..+0.00015.
  - V2 runs ~0.0055 above public; differences at 4e-5 have flipped order on public before.
  - The drops were selected on V2 (mildly optimistic), and several XGB legs early-stop on V2.
  - The most trustworthy parts: the drift-robust / time-hygiene legs and the sampling fix (gain on every seed), plus
    8 / 8 blocks for the final compositions.

## 2026-11-25 23:02 - Claude Code - Dreaming pass #24 (early, Siddhant's request): entries #198-#208
- Re-read since pass #23:
  - FINAL22 (Siddhant's pick: 24 - 3 Arsen XGB + fw54, V2 0.84191, out/final22/FINAL22_drop3arsenxgb_fw54.csv
    ba4cea014028);
  - FINAL23 (+ A_fw54, V2 0.841920, 92c040af8f4c);
  - N2 round 3; A_fw54 / B_fw54 full fits (6932b3daf438 / cc8b8c58811f);
  - n1c arm C (CA / CB: N1b minus 14 item-copy cols + fw54, V2 0.84131 / 0.84128, CB flat on stale banks);
  - blendlab NN-vs-GBDT time slopes (direction consistent, not significant); nn_mini TabM top-k.
- Paid off:
  - (1) Diagnosing the MECHANISM of a win. N1b's booster gains showed feature54 copies, which led to N2 (fw54) and
    then to n1c's copy-pruned arm C, all better XGB legs.
  - (2) 2-3 min H100 screens in parallel with 3 paired seeds: ~30 arms tested in an hour for ~$10, real 1e-4
    effects separated from noise.
  - (3) Judging additions against the actual final pool.
- Hours died:
  - Duplicate work across sessions: two "pass #23" entries; n1c's arm C and tabr's A / B_fw54 overlap.
  - Earlier GPU scheduling (oversized memory request, non-L4 segfault).
- Allocation to the deadline (~55 min):
  - **FREEZE new model work.**
  - merge TOP: final pick among FINAL22 / FINAL23 / (FINAL23 with n1bB -> B_fw54) / CA-CB variants, and 1_all_eq
    as the second; verify the chosen csv.
  - GPU only for a full fit Siddhant explicitly picks.
- Heuristics now wrong:
  - "N1b's neighbour columns carry new information": mostly near-copies of feature54 (N2; n1c's copy pruning keeps
    the gain).
  - "Weight more is better": 2-3x beats 4x.
- Lessons added: mechanism-first debugging of a win; coordinate claims across sessions before running similar arms.
- Watermark: last pass = entry #209 (this), next due #219.

## 2026-11-25 23:00 - Claude Code - FINAL23b built = FINAL23 with B_fw54 in place of n1bB (V2 0.841926, +0.000006 vs FINAL23, both halves, 6/8). NOT submitted
- File: **out/final22/FINAL23b_bfw54.csv, sha256 88560ae47fb4**; build_final22.py --plus-afw54 --swap-bfw54 (record
  work/final22/final23b.json). B_fw54 test = out/merge/test/n2_B_fw54.csv (n1, sha cc8b8c58811f, 2 seeds x 496 rounds);
  V2 = 3-seed mean (0.84127).
- V2 0.841926 (h1 0.841009, h2 0.842125); vs FINAL23 +0.0000062 (h1 +0.0000028, h2 +0.0000098, 6/8 blocks); vs the
  0.83529 recipe +0.000181. Same checks as FINAL22 (24-leg rebuild 1e-16, sha-pinned legs, ids / rows / range).

## 2026-11-25 23:06 - Claude Code (n1c) - CA / CB vs FINAL23b (CPU): + CA + CB = +0.000012 V2 (h1 +0.000019, h2 +0.000007, 5/8); swaps for A_fw54 / B_fw54 ~0. Full fit NOT launched (Siddhant: hold)
- Script work/n1c/vs_final23b.py -> vs_final23b.json. FINAL23b rebuilt from its leg list to V2 0.841926 (= record).
- V2 preds: fw54 2-seed, A_fw54 / B_fw54 3-seed (as in build_final22), CA / CB 2-seed.

| change to FINAL23b (23 legs, equal prob mean) | dV2 | dh1 | dh2 | blocks + |
|---|---|---|---|---|
| + CA + CB | +0.000012 | +0.000019 | +0.000007 | 5/8 |
| + CA | +0.000009 | +0.000012 | +0.000006 | 4/8 |
| + CB | +0.000006 | +0.000009 | +0.000002 | 6/8 |
| A_fw54 -> CA, B_fw54 -> CB | +0.000005 | +0.000011 | -0.000003 | 5/8 |
| n1bA -> CA | -0.000000 | +0.000004 | -0.000007 | 4/8 |

- Logit corr CA ~ A_fw54 0.9994, CB ~ B_fw54 0.9994. Solo CA 0.84131 / CB 0.84128 vs A_fw54 / B_fw54 0.84127 (3-seed).
- Reading: tabr's copy-kept A / B_fw54 (full fits done) already carry most of arm C's value; removing the copy columns
  is a small extra. CA + CB full fits (n1c_modal.run_final, 2 H100 ~12 min, ~$1.6) would add +0.000012 to FINAL23b.
  Siddhant 23:00: hold the full fit while the Argument / feature-weight sessions look for more.

## 2026-11-25 23:08 - Claude Code - Dreaming pass #25 (early, Siddhant's request): entries #209-#211 + the N-line arc N1 -> N1b -> N2 -> arm C
- Note: pass #24 ran at 23:02 (entries #198-#208, FREEZE new model work). This pass covers only what came after it,
  plus the whole neighbour / column-sampling arc, because Siddhant asked for a pass before any CA / CB full fit.
- The arc in numbers (V2 solo, sid 1771ead8 recipe, plain XGB 0.84100):
  - N1 neighbours, train rows see future neighbours: 0.84073 (-0.00027; train / serve skew).
  - N1b A, past-only neighbours: 0.84116; decays to 0.84086 with a 36 h-old bank. B, staleness-matched: 0.84106, flat.
  - N2: most of N1b's gain was copies of feature54 raising its sampling rate under colsample 0.5; fw54 0.84119
    (4 / 4 seeds, +0.00016 per seed).
  - A / B_fw54 0.84127; n1c CA / CB (copies out) 0.84131 / 0.84128. Two mechanisms, roughly additive: sampling
    (~+0.0002) and neighbour signal (~+0.0001).
- Paid off: dissecting a win's booster gains (pass #24 lesson, confirmed again); the pseudo-horizon fold (it found
  A's decay and B's flatness, which V2 alone cannot show); paired seed checks.
- Hours died: the n1c and tabr sessions built near-identical arm-C variants in parallel (A_fw54 vs CA, corr 0.9994),
  despite pass #24's claim lesson. The starved-feature follow-up (latent_u4_v6 3x) cost ~$1 and was negative.
- Allocation (allocation only; deadline 23:59):
  - merge / final pick stays TOP (pass #24 unchanged).
  - n1c: closed after this entry. Its full fit (+0.000012 on FINAL23b) is Siddhant's call; no new n1c arms.
  - Feature-weight work in the Argument session: its result goes to the final pool the same way (vs FINAL23b).
- Heuristics now wrong: "copy columns cause the stale-bank decay" (n1c's first theory). Once fw54 is in, AF decays only
  -0.00008 at 36 h; flatness comes from staleness-matched training rows (rule B), not from removing copies.
- Lessons added: starvation index for column sampling; a sampling fix removes the decay channel of copy columns.
- Watermark: last pass = entry #212 (this), next due #222.

## 2026-11-25 23:07 - Claude Code (nn_mini) - epochs cap 25 (k250, k400; seeds 202/303; V2 only): no change. Path closed
- Siddhant go 22:59 (~$0.5, krishna H100, 2 containers, 4 runs of 1.6-2.6 min). Arms k250e25 / k400e25 = --epochs 25.
- Result: best epoch 8 (s202) and 15 (s303) again, V2 AUCs bit-identical to the 15-cap runs (k250 0.84130 / 0.84099,
  k400 0.84127 / 0.84106). Epoch 15 was the true peak (patience 4 stopped at 19); the cap did not bind. DEAD.
- Path summary (LOG 22:58 + this): best recipe = Arsen's minitop250 as is; k400 +0.00003 bag (noise), k150 -0.00021,
  recency 24 h @ lr/10 ~0, epochs 25 = 0. Lever 2 (drop feature57-59) was already in his base. Lever 3 (history
  dropout) not run: item/author history columns are masked and unmapped. No test preds made (V2 only, Siddhant).
- Volume: tf-sharechat:/nn_mini/{k250e25,k400e25} on krishna (preds + weights); not downloaded (duplicates of k250/k400).

## 2026-11-25 23:09 - Claude Code (fwcore) - Stable-core XGB + feature_weights on feature54 (2x / 3x, 6 seeds, chow): no gain; swap into FINAL23b -0.000004. DEAD
- Why: n1's N2 finding (sid XGB fw54 3x +0.00019) applied to our strongest XGB leg (colsample .5). Siddhant ~22:55: try it.
  Code work/fwcore/fw_chow.py (app fwcore-xgb, own app), queue_fw.py, eval_fw.py -> eval_fw.json; runs.jsonl.
  V2 preds out/fwcore/fwsc{2,3}_s{30..35}_v2.npy (also on chow ts-sharechat:/out/).
- Per seed vs the plain stable-core twin (same seed):
  - 2x: -0.000017 / +0.000081 / -0.000098 / -0.000008 / +0.000163 / +0.000030 (3/6 up); 6-seed leg 0.841249 vs 0.841240
    (+0.000009; h1 -0.000004, h2 +0.000026).
  - 3x: -0.000019 / +0.000062 / +0.000016 / -0.000070 / -0.000034 / +0.000132 (3/6 up); leg 0.841238 (-0.000001).
- In FINAL23b's equal mean (V2 0.841926): swap stablecore -> fwsc2 -0.000004 (3/8), fwsc3 -0.000004 (4/8); add either
  -0.000004. Not kept; no full refits run.
- Reading: the feature54 starvation fix that helps sid's recipe does not carry to the stable core (548 drift-pruned cols,
  mcw 80); the reason is not established. Spend ~12 V2 jobs on chow (~5 min each).

## 2026-11-25 23:21 - Claude Code (nn_mini) - TabM-mini k250 + feature54 repeated x3 (manual oversampling), V2 only
- Siddhant 23:10: "repeat the feature thrice manually in training data"; NN chosen, go ~$0.3 (krishna H100, 2 runs 1.6-1.7 min).
- Code: tabm_experiment.py --repeat-col feature54 --repeat-n 3 appends 2 copies to the input list (260 inputs vs 258);
  each copy gets its own PLE embedding (TabM has no column sampling, so this is extra capacity, not sampling odds).
- Verified with work/nn_mini/score.py (same reads as LOG 22:58). Runs are deterministic, so deltas vs k250 are paired.

| variant | bag V2 | s202 | s303 | novel (11.1%) | seen | late 8-13 h | slope10 | +25th | replace minitop250_bag |
|---|---|---|---|---|---|---|---|---|---|
| k250 (base) | 0.84130 | 0.84130 | 0.84099 | 0.82336 | 0.84323 | 0.84160 | +0.00004 | +0.000016 | 0 |
| k250 + f54 x3 | 0.84127 | 0.84134 | 0.84104 | **0.82359** | 0.84317 | 0.84151 | -0.00012 | +0.000022 | +0.000007 |

- Per seed: +0.00004 / +0.00005 (2/2 up). Bag: -0.00003 (seeds more alike: s202 best epoch 8 -> 15). All within noise.
- Novel-item AUC +0.00023, seen -0.00006, late hours -0.00009: feature54 (constant within an item, likely video length)
  helps unseen items, matching the cold-start theory. Pool: replace minitop250_bag +0.000007, as a 25th leg +0.000022.
- Verdict: per-seed solo gain (kept by the any-positive rule at seed level), bag-level 0. Not a leg change worth a
  full refit tonight. sha256 valid: s202 1d11153109ae, s303 e77f5d11b03f (rec 3b692a5b3344 / d5dd1e214b18).
  Files out/nn_mini/k250f54x3/ + tf-sharechat:/nn_mini/k250f54x3 (krishna).

## 2026-11-25 23:21 - Claude Code (fw-others) - bagcs + feature_weights: fw54 1.5 + latent_30_46 1.5 SHIPS as bagcs swap (+0.000006 on FINAL23b)
- Starve analysis (work/fwcore/starve_analysis.py, root_share.py; saved FULL boosters): feature54 is #1 root split (bagcs 26.5%, stablecore 17.8% of trees);
  latent_30_46 (pos 530) is #1 total_gain (bagcs 29%, stablecore 26%) and #2 root; everything else < 3.5% gain share.
- bagcs (630 cols, colsample .6, subsample .8, seeds 10-14) + feature_weights, chow app fwcore-xgb, paired vs plain bagcs (V2 family .840968):
  | tag | fw | family V2 | d | dh1 | dh2 | swap into FINAL23b (0.841926) |
  | fwbag15 | {54:1.5} | .841101 | +.000134 | +.000053 | +.000226 | +.000003 (h1 -.000002, 4/8) |
  | fwbag2 | {54:2} | .840980 | +.000012 | -.000105 | +.000146 | -.000003 vs FINAL23 |
  | fwbag2x530 | {54:2, 530:1.5} | .841142 | +.000174 | +.000164 | +.000186 | +.000005 (h1 +3e-6 h2 +6e-6, 5/8) |
  | **fwbag15x530** | {54:1.5, 530:1.5} | .841152 | **+.000184** | +.000236 | +.000133 | **+.000006** (h1 +7e-6 h2 +3e-6, 6/8) |
- Per seed fwbag15x530 vs plain: +0, +15, +31, +8, +37 e-5. Full refits (rounds = own best_iter x1.2: 482/352/481/431/418), all 1,037,090 rows,
  finite, nfit 1,537,638, test_mean matches: out/fwbag/full/FULL_fwbag15x530_s{10..14}_test.npy (sha c4f270a3 43e78f56 3e06412d 0c4582f0 1f682a1b),
  mean5 at FULL_fwbag15x530_mean5_test.npy. fwbag2x530 also fully refit (out/fwbag/full/FULL_fwbag2x530_*). Handed to Argument session 23:20.
- Arsen GBDT legs: no weighted twin possible. corrected_cat: no rsm (CatBoost rsm on GPU = pairwise only). lgb31ord: feature_fraction .7 is
  uniform; LightGBM has no per-feature sampling weight (feature_contri scales split gain only; docs checked).
- Lesson: on bagcs (c .6) fw 1.5 (inclusion ~75%) beats 2 (~84%); adding the #1-gain column at the same weight helped, unlike top-5/10 blocks on sid XGB.

## 2026-11-25 23:22 - Claude Code - FINAL23c built = FINAL23b with fw-others' weighted bagcs (fwbag15x530) in place of bagcs: V2 0.841932 (+0.000006 vs FINAL23b, both halves, 6/8). NOT submitted
- File: **out/final22/FINAL23c_bfw54_fwbag.csv, sha256 ddfda7a2b3d9**; build_final22.py --plus-afw54 --swap-bfw54 --swap-fwbag
  (record work/final22/final23c.json). fwbag = 5 full refits out/fwbag/full/FULL_fwbag15x530_s{10..14}_test.npy, each checked
  against its result record (full, rounds 482/352/481/431/418, nfit 1,537,638, fw {feature54 1.5, latent_30_46 1.5}, test mean).
- 23 legs: cb, nn, tf, realmlp, lgb31ord, mini101_bag, miniraw101_bag, minitop250_bag, corrected_cat_bag, tabm_ple, tabm_ple32,
  tabm_rawple, tabm_raw42, tabm_raw48, drift_pruned, fwbag, negds, stablecore, dart, n1bA, B_fw54, fw54, A_fw54.
- V2 0.841932 (h1 0.841017, h2 0.842128); vs FINAL23b +0.0000057 (h1 +0.0000073, h2 +0.0000034, 6/8); vs the 0.83529
  recipe +0.000187. Range 4.8e-05..0.636, mean 0.04930; Spearman vs 1_all_eq 0.99973.

## 2026-11-25 23:33 - Claude Code (ensemble) - FINAL23c weight-tuned (fit V2 h1, score h2): 50/50 hill-climb+equal = h2 +0.000039 (3/4 blocks, P>0 0.93, CI spans 0). File out/ensemble/FINAL23c_w.csv. NOT submitted
- Siddhant 23:27 "Weight-tune FINAL23c". Script work/ensemble/weight_final23c.py (149 s CPU, $0) -> weight_final23c.json/.log.
  Same 23 full-refit legs as FINAL23c; V2 rebuilt 0.841932 = record; test rebuild of FINAL23c max |diff| 2e-16.
- Protocol: weights fit on V2 h1 only, scored on h2 vs FINAL23c's equal mean; 200 paired h2 bootstraps. Pick rule fixed
  before scoring: highest bootstrap 2.5% bound with dh2 > 0. Shipped = the h1-fit weights that were scored.

| method (fit h1) | dh1 in-sample | dh2 | h2 blocks + | boot dh2 95% | P>0 | legs |
|---|---|---|---|---|---|---|
| Caruana 60 | +0.000184 | +0.000047 | 3/4 | [-0.000061, +0.000139] | 0.83 | 10 |
| hill-climb from equal | +0.000178 | +0.000049 | 3/4 | [-0.000050, +0.000141] | 0.83 | 23 |
| 50/50 Caruana + equal | +0.000104 | +0.000037 | 3/4 | [-0.000017, +0.000082] | 0.91 | 23 |
| **50/50 hill + equal (pick)** | +0.000101 | **+0.000039** | 3/4 | [-0.000011, +0.000085] | **0.93** | 23 |

- File: **out/ensemble/FINAL23c_w.csv, sha256 1d704ba4c712**; Spearman vs FINAL23c 0.99995; V2 0.842004 (partly
  in-sample: only dh2 is honest). Weights: minitop250_bag .091, fwbag .091, miniraw101_bag .077, n1bA .077, B_fw54 .074,
  tabm_raw48 .065, dart .065, corrected_cat_bag .056, tabm_raw42 .056, tabm_rawple .049, the other 13 legs .022-.025.
- Read: on the 24-leg pool weight search gave h2 +0.00011..+0.00013 (LOG 23:00); on FINAL23c only +0.00004-0.00005,
  because FINAL23c already dropped Arsen's 3 XGBs and added the strong XGB legs. Every CI spans 0. Horizon risk as
  before (h2 = 8-13 h, test median 40 h); the 50/50 shrink is the cautious version.
- Inventory (scratch, same session): 95 models with V2 preds, 39 with full refits; no full-refit model outside FINAL23b
  adds > +0.000002 except extra seeds of bags already in (= upweights). Best non-refit adds: TabM-mini k250f54x3 +0.000021,
  k150 +0.000016, k250 / k400 +0.000015, CA + CB +0.000012.

## 2026-11-25 23:32 - Claude Code (fwcore) - 3 XGBs each weighting a different top column 2x (Siddhant's idea): blend negative in every form. DEAD; FINAL23c stays
- bagcs recipe (630 cols, colsample .6, subsample .8), feature_weights 2x on ONE column each: latent_30_46 (s10), feature54
  (s11), latent_32_43 (s12); top-3 gain columns from work/fwcore/starve_analysis.json. V2 + full refits (420 rounds) launched
  together. Code work/fwcore/queue_tri.py, fetch_eval_tri.py -> eval_tri.json; runs_tri.jsonl; preds out/fwcore/tri/.
- Solo vs plain bagcs (same seed): tri530 -0.000035 (h1 +0.000078, h2 -0.00013); tri15 +0.000235 (h2 +0.000447);
  tri541 +0.000132. 3-model mean 0.840943 (vs fwbag 5-seed 0.841152).
- In FINAL23c (V2 0.841932): + trio as 1 leg -0.000007 (3/8); + 3 legs -0.000027 (3/8); trio in place of fwbag -0.000006
  (2/8). Not kept; the full refits are on chow ts-sharechat:/out/FULL_tri*_s1{0,1,2}_*, out/fwcore/tri/.

## 2026-11-25 23:39 - Claude Code (fw-others) - final check of the fwbag leg in FINAL23c: clean; no further fw runs launched (deadline)
- FINAL23c (build_final22.py --swap-fwbag) loads out/fwbag/full/FULL_fwbag15x530_s10..14 + V2 fwbag15x530_s10..14 = the shipped leg; V2 0.841932 matches.
- Test vs V2 behaviour consistent: fwbag mean5 vs plain bagcs full Spearman 0.99923 (V2 side 0.99920); test mean 0.04911 vs 0.04907
  (V2 0.05014 vs 0.05015); range [6e-5, 0.645]. No sign of a test-only shift.
- Not run: fw {54,530} on negds / drift_pruned / stablecore (stablecore fw54 already dead, LOG 23:07; trio dead, LOG 23:32).
  A V2 + refit + rebuild cycle is ~15 min and the expected blend gain is ~+0.000005; not worth risking the 23:59 file.

## 2026-11-25 23:38 - Claude Code (tabr) - LightGBM copy-column twin (lgb31ord + 1 / 2 extra copies of feature54): DEAD, solo -0.00013 / -0.00010, FINAL23b swap -0.000006 both
- Siddhant 23:15 "try this on v2 fast". Arsen's v2 train_lgb.py UNCHANGED (feature_fraction .7, seed 101, deterministic)
  on caches with 0 / 1 / 2 extra exact copies of feature54 (work/lgbdup/dup_features.py; chow app lgb-dup54, CPU,
  3 containers in parallel, ~13 min each). Eval work/lgbdup/eval_lgbdup.py -> eval_lgbdup.json.
- c0 (plain) reproduces Arsen's original exactly: V2 0.84077, every delta 0 (twin check passed).

| arm | presence | V2 | h1 / h2 | d vs c0 | blocks up | swap into FINAL23b (h1 / h2, blocks) |
|---|---|---|---|---|---|---|
| c0 plain | 70% | 0.84077 | .83997 / .84086 | 0 | - | 0 |
| c1 (2 cols) | 91% | 0.84064 | .83987 / .84070 | -0.00013 | 2/8 | -0.0000057 (-.0000053 / -.0000068, 2/8) |
| c2 (3 cols) | 97% | 0.84067 | .83988 / .84076 | -0.00010 | 3/8 | -0.0000060 (-.0000059 / -.0000062, 3/8) |

- Reading: the feature54 starvation fix does not carry to LightGBM (leaf-wise, 31 leaves, 70% sampling): it loses on
  both halves. Same as the stable-core result: the fix helps only the sid XGB recipe (colsample .5) and bagcs (.6).
  Single seed (his seed 101 is hard-coded), so +-0.0001 is near noise, but the direction is negative in both arms. Not kept.
- Outputs: out/lgbdup/lgb31ord_c{0,1,2}/ (V2 preds, V2-model test preds, models). No full fit.

## 2026-11-25 23:41 - Claude Code (ensemble) - FINAL23c CROSS-FIT weights: honest estimate +0.000033 (h1->h2 +0.000039, h2->h1 +0.000028). File out/ensemble/FINAL23c_xw.csv. NOT submitted
- Siddhant 23:36 "Cross-fit weights first". Script work/ensemble/crossfit_final23c.py (120 s CPU) -> crossfit_final23c.json/.log.
  Same 23 full-refit legs; rebuild checks as LOG 23:33 (V2 0.841932, test max |diff| 2e-16).
- Hill-climb from equal fit on one half, scored on the other (both honest), 200 paired bootstraps per half:

| weights | scored on | d vs FINAL23c | blocks + | boot 95% | P>0 |
|---|---|---|---|---|---|
| hill fit h1 | h2 | +0.000049 | 3/4 | [-0.000050, +0.000141] | 0.83 |
| hill fit h2 | h1 | +0.000001 | 2/4 | [-0.000121, +0.000128] | 0.49 |
| 50/50 (hill h1 + equal) | h2 | +0.000039 | 3/4 | [-0.000011, +0.000085] | 0.93 |
| 50/50 (hill h2 + equal) | h1 | +0.000028 | 2/4 | [-0.000032, +0.000090] | 0.78 |

- Honest cross-fit estimate of the 50/50 procedure: **+0.000033**. Unshrunk weights do not transfer h2 -> h1 (+0.000001);
  the shrink is what holds. Weight vectors from the two halves correlate only 0.42; the stable signal is upweighting
  minitop250_bag, miniraw101_bag and n1bA.
- Final = 0.5 * mean(w_h1, w_h2) + 0.5 * equal: **out/ensemble/FINAL23c_xw.csv, sha256 f2001c638493**; uses all V2 rows
  (incl. the latest hours). Weights: minitop250_bag .115, miniraw101_bag .098, n1bA .089, A_fw54 .060, fwbag .060,
  B_fw54 .048, realmlp .046, corrected_cat_bag .045, tabm_raw48 .044, dart .044, raw42 .040, stablecore .038, rawple .036,
  rest .022-.029. Spearman vs FINAL23c 0.99994, vs FINAL23c_w 0.99998. V2 0.842011 (in-sample, not a score).

## 2026-11-25 23:40 - Claude Code (nn_mini) - NN feature analysis (what TabM-mini misses) + target-aware PLE bins: DEAD
- Siddhant 23:25: "do feature analysis, find tricks like fw54 for XGBoost but in neural nets".
- Analysis (CPU, work/nn_mini/fa_residual.py; Arsen's row features rebuilt for the V2 rows from parquet):
  - Residual XGB on the k250 2-seed bag's logit (base_margin), fit V2 h1, eval h2, colsample 1.0: lift only **+0.00008**
    (17 rounds). The NN leaves little that trees can find. Top residual gain: hour_sin .025, feature54 .021, then
    embedding interactions not in top-250 (dot_30_40, latent_27_46, cos_30_40, ...). Fit-window ID counts: not in top 40.
  - feature54 (7,908 values, 45-300, likely video length capped at 300 s): watch rate falls 5% -> 0.06% across the top
    30%. NN per-bin logit error is worse than GBDT in that tail (top bin -0.61 vs -0.38; weighted |gap| .085 vs .066).
  - hour: NN and GBDT show the same per-hour gaps (.058 vs .062), so it is distribution shift, not NN under-use.
- Arm (Siddhant go 23:30, ~$0.5): target-aware PLE bins (rtdl compute_bins with a tree, fit rows only, 300k sample,
  min_samples_leaf 64), k250, seeds 202/303, V2 only. Code: --tree-mid in work/nn_mini/tabm_experiment.py.

| arm | bag V2 | s202 | s303 | novel | late | slope10 | +25th | edges/feature (median) |
|---|---|---|---|---|---|---|---|---|
| k250 quantile bins (base) | 0.84130 | 0.84130 | 0.84099 | 0.82336 | 0.84160 | +0.00004 | +0.000016 | 33 |
| k250t4 (impurity 1e-4) | 0.84041 | 0.84033 | 0.84040 | 0.82108 | 0.84104 | +0.00053 | -0.000001 | 3 |
| k250t5 (impurity 1e-5) | 0.84066 | 0.84060 | 0.84063 | 0.82151 | 0.84124 | +0.00060 | +0.000001 | 6 |

- Both lose 0.0006-0.0009 solo (4/4 seeds down); fewer bins lose more. Tree bins collapse most features to 2-6 edges:
  the NN needs resolution on features whose value is in interactions, not marginal splits. DEAD. (Time slope is much
  flatter, +0.0005/10 h, but strength first.)
- sha256 valid: t4 15c043c1a80f / 55246df40912, t5 7d67f0d3e3c9 / 016c57fe5589. Files out/nn_mini/k250t{4,5}/.
- Net for the NN: the only positive NN-side "fw54" signal is the feature54 x3 repeat (LOG 23:21, +0.00004/+0.00005 per
  seed). The bin-count direction says more bins, not fewer: untried (e.g. 64 quantile bins or more bins on feature54 only).

## 2026-11-25 23:57 - Claude Code (ensemble) - 4-fold time-blocked cross-fit sweep (3 pools x hill / Caruana / logit-hill x shrink): best full-refit file FINAL23c_cv4 (+0.000046, 3/4 folds); refits of TabM-mini k250f54x3 + n1c CA/CB/k400 would add ~+0.00003 more. NOT submitted
- work/ensemble/sweep_cv4.py (735 s, 8 cores) -> sweep_cv4.json/.log; build_cv4.py -> out/ensemble/FINAL23c_cv4.csv (json alongside).
- Fit on 3 V2 time blocks, score the 4th, vs FINAL23c equal mean. P0 = FINAL23c 23 legs: hill l=.25 +0.000029 (4/4), l=.5 +0.000046 (3/4),
  l=.75 +0.000051 (3/4), Caruana .5 +0.000040, logit-hill .5 +0.000029. Fold 3 is negative for every l >= .5.
- P1 (+ 9 free full-refit legs: d5, d8, d3_101_bag, n1bB, bagcs, xgb, n1, fwbag2x530, dcn): equal -0.000079, best +0.000032. Adding them hurts.
- P2 (+ mini_k400, mini_k250f54x3, CA, CB; NO full refits): equal +0.000043 (4/4), hill .5 +0.000069, Caruana .5 +0.000073. Top weights
  mini_k250f54x3, CA. These need full refits before use.
- File: out/ensemble/FINAL23c_cv4.csv = P0 hill l=.5, weights = mean of 4 fold fits; Spearman vs FINAL23c 0.99992; FINAL23c rebuild 1e-16.

## 2026-11-30 - Claude Code - Postmortem vs the 2nd-place write-up; hive template adapted (no experiment, $0)
- Trigger: Siddhant shared the 2nd-place write-up ("The post embeddings remember who watched": public 0.89382 without
  request_id, row-only track_a 0.83441). We finished ~50th at ~0.835.
- Finding: we found the same three informative head pairs on day 1 (research-brief-full-history.md:249) but logged an
  untested "frozen recommender" interpretation (LOG #147, #151) and never read rows as per-item timelines.
- Written: LESSONS.md postmortem section; research/assumptions.md (new register, seeded with the re-graded ShareChat
  assumptions); SOUL.md section 4 failure mode.
- Template adaptation (AGENTS.md, Siddhant asked 2026-11-30): day one gains a data-generating-process pass (step 5)
  and an unrestricted-ceiling measurement (step 6); shared memory gains research/assumptions.md; How work runs gains
  an investigation budget, leaderboard-gap accounting, the null-oracle rule, and "rules limit what we submit, not what
  we look at"; the dreaming pass re-reads ASSUMED lines; the human section gains a concern for priors with no kill
  criterion.
- Not verified on data: train.parquet is not on this machine, so the item-level embedding check was not run here.

## 2026-11-30 - Claude Code - Postmortem reframed: missed understanding, not score (no experiment, $0)
- Trigger: Siddhant pointed out that track_b reads future rows, so it is useless to ShareChat in production.
- Numbers: our best public 0.83529 (STATUS.md) vs 2nd place's compliant row-only track_a 0.83441. Their 0.89382 comes
  from later rows of the same post (a future-row leak); their past-only signals added ~+0.0001.
- Edited: LESSONS.md postmortem (what the miss cost; leak rule), README.md (summary, §4 lesson, §16, §17; fixed the claim
  that the trace was "legal, inside the row"), SOUL.md failure mode, AGENTS.md day-one step 5 note,
  research/assumptions.md (leak note; row-only ceiling ~0.84 TESTED by 2nd place).
