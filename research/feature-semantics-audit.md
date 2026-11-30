# Feature-semantics audit — full-file census (Muse, 2026-11-24)

_Method: polars streaming over the full train.parquet (1,537,638 rows). Every
Int64 column: n_unique, null rate, min/max, range coverage, corr with row
index, epoch-magnitude flag, target-rate monotonicity screen (per-value rates
for ≤50 uniques; 20 quantile bins otherwise). Every List column: exact length
distribution + length-vs-label. Scripts: scratch/semantics_audit.py +
semantics_audit_lists.py; raw output: scratch/semantics_audit.json (VM)._

## Verdict 1 — embedding lists: the "variable length" belief was wrong

All 14 list columns (feature26–32, feature40–46) are **exactly 32 long on
every non-null row** (min = max = p50 = p99 = 32; frac >32 = 0, frac <32 = 0).
No truncation is happening anywhere, and length carries no signal (constant).
Nulls only: user side ~0.65%, video side ~0.016%. The pad/truncate language in
our loaders is a no-op. **This audit branch is closed with full-file proof.**

## Verdict 2 — the 88 Int64 columns are counters/ages/timestamps, not hidden IDs

Cardinality bands: 13 columns ≤50 uniques; 19 at 51–1,000; 26 at 1k–50k;
31 above 50k. But cardinality alone misleads — the high-cardinality block
(feature189–252, ~57 cols) shows **strongly monotone target-rate response**
to value (quantile-bin Spearman |ρ| mostly 0.5–0.97; e.g. feature221 +0.970,
feature222 +0.967, feature223 +0.965, feature239 −0.931). A nominal ID code
cannot produce a dose-response curve; these are counts, cumulative stats and
ages, and numeric treatment is correct. The known timestamps behave as
documented (feature57 mixed s/ms units, feature58 s, feature59 ms — already
replaced by ages/d58_59 in nn-pipeline). No int column has the flat/noisy
per-value rate signature of a hashed ID. The ID-like fields all live in the
string block (feature5/7/9/10/11/12/14/18–21/23/24), already handled as
categoricals or excluded by the frontier pipelines.

## Residual micro-candidates (cheap, champion-only, not new paths)

1. **feature110, feature131, feature134, feature135** — the only low-cardinality
   ints (10–40 uniques) whose per-value watch rates are wide (0.044–0.099) but
   NON-monotone (|ρ| ≤ 0.36): the nominal-code signature. One A/B on the
   champion GBDT: native categorical vs numeric, identical folds. Expected
   value small (trees can isolate 10–40 levels by repeated splits); run once,
   keep only on the standard keep rule.
2. **feature190, feature195, feature196** — non-monotone binned rates
   (|ρ| ≤ 0.2, rate range ~0.033–0.059) at 58k–363k uniques. Checked: value
   corr with timestamp ≈ 0.02 → not ID-by-creation proxies. Consistent with
   saturating/U-shaped counters, which trees already split. **Closed, no test.**

## What the log/research re-read corrected (do not re-propose)

- Hadamard products / cross-pair cosines / self-dots: already tested by
  nn-pipeline (W2b) — slightly negative.
- Learned bilinear v1 (rank-4 per pair): dead — plain LR on the 49 dots +
  biases scores 0.811 vs bilinear 0.798 (LOG 2026-11-24 14:15). The v2 redesign
  (FwFM weights + low-rank residual, gated at LR +0.002) is sid's line, in
  their plan, not duplicated here.
- Watcher prototypes (item/author audience vectors): residual over c5 = 0
  (LOG 2026-11-24 14:20). Item/author watch rates: residual ≤ 0.
- No AUC decay with horizon to ~40h (same entry) — the CV→public gap is not a
  horizon effect.
- Correct embedding pairs are off-diagonal and already in every champion
  (49 crosses); diagonal-only was the day-1 error, fixed 2026-11-23 15:53.

_Compliance: train file only, read-only statistics, no request_id use._
