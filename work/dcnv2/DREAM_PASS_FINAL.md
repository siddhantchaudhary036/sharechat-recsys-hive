# DCN-v2 path — DREAM PASS FINAL (at it20 completion, 2026-11-24)

Re-read of the full DCN-v2 iteration log (it1–it20, results.jsonl,
results_hp.jsonl, README.md) at path wrap-up.

## What paid off

- The branch ablations (it7–it9, 3 iterations) were the highest-value spend
  on the path: they settled the architecture question decisively —
  deep-only (0.8122) ≈ parallel (0.8118) > stacked (0.8087) > cross-only
  (0.7978). Everything after it9 was tuning a plain MLP, knowingly.
- The rank sweep (it4–it6) produced a clean monotone result — 16 > 32 > 64 >
  full (0.8118 / 0.8095 / 0.8017 / 0.7775) — low-rank regularisation is real,
  and full-rank collapse (−0.0343) is the path's clearest warning number.
- Shrinking the deep tower (it11, hidden 128) gave the path's best 60k
  scores (0.8151 @6 epochs, 0.8155 @8 epochs) and its only 150k-confirmed
  config.
- The crosses-off ablation (it20, 0.8001, −0.0154) closed the path with a
  positive confirmation: the engineered 49 crosses are the shared signal
  across both NN paths, worth more than any architecture choice tested.

## Where hours died

- Roughly half the wakes were spent relaunching silently-killed runs
  (it3, it7, it9, it11, it12, it13, it14, it16, it17, it20 all killed at
  least once). The training itself is ~30s per iteration; the grind's
  real cost was the wake cadence around the VM reaper, not compute.
- The post-ablation tuning axes (dropout, lr, epochs, batch — it12–it19,
  8 iterations) all landed within ±0.003 of the champion and inside the
  ±0.004 seed-noise band. They confirmed defaults rather than finding
  gains; with hindsight, 4 of those 8 slots would have been better spent
  on seed replicates or a 150k probe of the it11 config (which the HP
  track in fact provided: 0.8253 / 0.8261).

## What the path is worth vs the retrieval champion

- Retrieval champion: 0.8136 @60k; 0.8256 / 0.8259 @150k (mean 0.82575).
- DCN-v2 path best: 0.8155 @60k (it17, single seed, unconfirmed at 150k);
  HP-confirmed it11 config: 0.8253 / 0.8261 @150k (mean 0.8257).
- Verdict: a TIE at 150k, within noise at 60k. The DCN-v2 path adds no
  architecture gain over the retrieval path — both reduce to "MLP over
  numerics + embedding geometry + engineered crosses". Its value is as a
  diversity leg: a small deep-only MLP (hidden 128) trained on the same
  surface will decorrelate somewhat from the retrieval encoder and the
  GBDT legs, so it is a plausible ensemble member, not a new champion.

## What a successor should do

- Do not re-walk DCN cross-network variants on this feature surface; the
  explicit cross branch is falsified here (see LESSONS.md).
- If this leg is used, use the it11 recipe (deep-only, hidden 128, dropout
  0.1, lr 0.001, epochs 6, batch 1024, crosses on), seed-bagged — and take
  any further gains from scale (full train set) rather than architecture,
  since both NN paths showed scale 60k→150k ≈ +0.020, dwarfing every
  architecture delta measured.
- Spend probe slots on replicates before new axes: at ±0.004 seed noise,
  single-seed 60k deltas below that band are not decisions.
