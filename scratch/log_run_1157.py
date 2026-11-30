import pathlib, datetime
root = pathlib.Path(r"~\Downloads\ML-Competitions\sharechat-recsys")
log = root/"LOG.md"
entry = """
---
## 2026-11-23 12:20 - Muse (grind cron) - v3c COMPLETE (TE, NOT a candidate); CV FE_F1R_tepast = 0.82068 (past-only TE neutral)
- Path: gbdt-baseline + cv-pipeline
- What: (1) Kaggle sharechat-train-v3c status = COMPLETE. Output already fetched to VM staging out-v3c: submission.csv verified 1,037,090 rows, 0 NaNs, sha256 60ebd04bfba10910eed6a664c5e93bc71c5f91f010e61bde04624be13a9636e7, pred mean 0.1432. Tail-OOT 0.87383 (best_iter 214) - the same inflated TE signature as v2 (OOT 0.87338 -> public 0.79559). v3c carries full-train TE, so it is NOT a submission candidate; Muse submitted nothing (total ban, day quota 5/5 already used by human-approved lines). (2) Modal CV wave finished (all sharechat-cv apps stopped): fetched cv_results_FE_F1R_tepast.json from sharechat-data /out-cv. Config = F1R + te_past (past-only author/item TE). Folds: 0.82093/0.81622/0.82071/0.82224/0.82330. (3) Kaggle census: cv-b still RUNNING (duplicates Modal B, already verified 0.82044); v4 ERROR (stale v1 log); v4c RUNNING - the clean raw-dims no-TE line is in flight, do not duplicate. Memory pre-flight: no training launched this run (fetch/verify only, <300MB).
- Result: **CV FE_F1R_tepast fold MEAN 0.82068 +/- 0.00242, OOF 0.82070, tail-OOT 0.82342.** Delta vs A (0.82048) = +0.00020, vs B (0.82044) = +0.00024 - past-only TE is NEUTRAL on honest CV, like every wave-1 embedding variant (range 0.82044-0.82077). Best CV remains FE_F1R_nv 0.82077 +/- 0.00252. Distance to 0.90 target: ~0.079 - fixed-config GBDT is saturated on the current feature surface; next levers are model-side (CatBoost native cats CV config, GBDT zoo on Modal, author-regime reweighting), not more embedding treatments.
- Output: work/cv/cv_results_FE_F1R_tepast.json (clone, from Modal volume); v3c submission in VM staging out-v3c (hash above is the record)
- Verified by: kaggle_kernel.py status (v3c complete, cv-b running, v4c running, v4 error); pandas row/NaN/sha check on v3c submission; Modal volume get + JSON read for tepast; modal app list (all sharechat-cv apps stopped)
- Next: fetch cv-b (redundant) and v4c on completion (v4c: verify + hand over only if evidence supports it, never submit); launch CatBoost native-categorical CV config and Modal zoo after static_block fix; wave-2 FE = author-regime reweighting / block factor stats only
"""
with open(log, "a", encoding="utf-8") as f:
    f.write(entry)

abl = root/"work"/"cv"/"ablation_log.md"
t = abl.read_text(encoding="utf-8")
if "FE_F1R_tepast" not in t:
    row = "| 2026-11-23 | FE_F1R_tepast | F1R | te_past (past-only author/item TE) | expanding past-only TE, train-fold stats only | 0.82068 +/- 0.00242 (0.82342) | +0.0002 vs A | 0.86189 / 0.78597 | NEUTRAL - past-only TE does not move honest CV; full-train TE's OOT gain is leakage/drift, confirmed by v3c OOT 0.87383 pattern |\n"
    t = t.replace("_Wave-1 conclusion", row + "\n_Wave-1 conclusion")
    abl.write_text(t, encoding="utf-8")
    print("ablation updated")
else:
    print("ablation already has tepast")

st = root/"STATUS.md"
s = st.read_text(encoding="utf-8")
s = s.replace("**Best verified CV (grind target metric): 0.82048 +/- 0.00253 fold MEAN** - config A_base_ids_geo (642 feats, no raw dims, no TE), Kaggle sharechat-cv-a, 2026-11-23. Target is 0.90 CV fold mean (human, 2026-11-23); gap ~0.080, no verified path to 0.90 yet.",
"**Best verified CV (grind target metric): 0.82077 +/- 0.00252 fold MEAN** - config FE_F1R_nv (Modal CV wave, 2026-11-23). All wave-1 configs cluster 0.82044-0.82077 (A 0.82048, B/raw 0.82044, FE_F1_prod 0.82059, FE_F1R_tepast 0.82068) - fixed-config GBDT saturated on current features. Target is 0.90 CV fold mean; gap ~0.079, no verified path to 0.90 yet.")
s = s.replace("**Currently running (checked 11:52):** Kaggle v3c (carries TE - NOT a candidate) RUNNING; cv-b (B = A + raw dims) RUNNING; nn-v1 QUEUED (stale, Modal line superseded it); v4 ERROR (v2 repush produced no run log) - v4 (raw dims, NO TE) remains the cleanest untested lever. Modal CV wave (parallel line, apps created 11:39-11:43) RUNNING: 4 detached sharechat-cv apps; FE_F1_prod already DONE = 0.82059 (no-op).",
"**Currently running (checked 12:20):** Kaggle cv-b RUNNING (redundant - Modal B already verified 0.82044); v4c RUNNING (clean raw-dims, NO TE line); v3c COMPLETE (OOT 0.87383, TE-inflated, NOT a candidate, verified 1,037,090 rows sha 60ebd04b); v4 ERROR (stale). Modal CV wave DONE - all configs verified, all neutral.")
import re
s = re.sub(r"\*\*Last updated:.*", "**Last updated: 2026-11-23 12:20 IST - v3c complete (not a candidate); CV tepast 0.82068 neutral; best CV 0.82077 (FE_F1R_nv); wave-1 saturation confirmed; v4c running; day quota exhausted, submission ban in force**", s)
st.write_text(s, encoding="utf-8")
print("done")
