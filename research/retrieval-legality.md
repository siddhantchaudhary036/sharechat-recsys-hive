# Retrieval models (TabR / ModernNCA) — legality analysis

Question: can a model that, at prediction time, retrieves similar TRAIN
rows and attends over their features and labels be prize-eligible in this
competition? Researched 2026-11-23 against the verbatim rules
(inbox/rules.md), the 12 saved discussion threads (inbox/discussions/),
and the hive's compliance checklist (research/compliance-checklist.md).

## What the rules actually say (verified)

- ALLOWED, explicitly (organizer rulings, Avishek Pal / ysaraf):
  train-only target encoding; global train statistics; any in-row
  feature, including precomputed aggregates; learning from the public
  notebooks.
- BANNED, explicitly: `request_id` in any form (feature, grouping,
  slate context, teacher→student distillation); cross-row inference
  features; pseudo-labelling on test; any test-set statistic; rank /
  percentile transforms over prediction batches (blends are
  probability-averaging only).
- Prize eligibility: predictions must be row-independent — computable
  for each row on its own, from serving-time row-local information plus
  train-derived artifacts.
- NO ruling mentions neighbours, kNN, retrieval, or memory-based
  models. Searched all 12 discussion threads and the checklist on
  2026-11-23: zero hits. There is no direct precedent either way.

## The case that retrieval is legal

1. **The reference bank is a train-only artifact.** It is built once,
   from training rows only, frozen before any test prediction, and
   never updated with test data. Functionally it is part of the fitted
   model — the same status as a target-encoding table (other rows'
   labels, aggregated, keyed by ID), which the organizers explicitly
   blessed. A retrieval head is a smooth, learned generalisation of
   target encoding: a kernel-weighted average of train labels over a
   feature-space neighbourhood instead of an exact ID match.
2. **Memory-based models are a classical model family.** kNN, kernel
   machines, SVMs (support vectors are stored train rows), Gaussian
   processes and prototype networks all "store train rows" as part of
   the model. The rules ban specific abuses (slate context, test
   statistics, pseudo-labelling); they never ban a model class.
3. **Batch independence holds strictly — and is testable.** A test
   row's prediction depends only on (a) its own features and (b) the
   frozen train bank. It does not depend on any other test row, the
   batch composition, the slate, or request_id. Shuffling, splitting,
   or re-batching the test set cannot change any prediction. This is
   exactly the property the cross-row ban protects. Our code ships a
   unit check that proves it (predict a row alone vs inside a shuffled
   batch, assert identical outputs).
4. **No test information flows anywhere.** Normalisation statistics,
   the encoder, the bank, and the temperature are all fit on train
   only. No pseudo-labels: bank labels are true train labels.

## The residual risk (named honestly)

An organizer applying the strictest reading of "in-row features only"
could argue that attending over other rows' features at serving time —
even train rows — is not "row-local". We judge this unlikely (it would
also ban kNN and arguably TE tables, both unmentioned), but it is not
zero, and top submissions are code-reviewed by humans. Mitigations,
in order of strength:

1. **Distillation fallback.** Distil the retrieval model's outputs
   into a plain feed-forward MLP that takes only the row's own
   features. The served model is then unambiguously row-local; the
   retrieval model becomes a training-time teacher (teacher→student
   distillation is only banned for request_id, not in general).
   Cost: some of the gain may not survive distillation — measurable
   before any decision.
2. **Documentation.** This note + the path README ship in the repo the
   organizers re-run; the design's invariants are stated up front, not
   discovered.
3. **Ask the organizers.** A discussion post would settle it, at the
   cost of revealing the approach to competitors. That trade-off is
   the human's call, not an agent's. Default: do not ask.

## Design invariants (enforced in code, work/retrieval/)

- Bank = train rows ONLY. Inside CV, bank = the fold's fit window
  ONLY (a validation row's neighbours never include validation rows —
  the exact leak that killed v2's target encoding).
- No test row ever enters the bank; the bank is frozen before test
  prediction; test-time retrieval is read-only.
- All statistics (feature normalisation, encoder, temperature) are
  fit on train only.
- Prediction is a pure function of (row, frozen bank): the
  batch-independence unit check must pass before any result is logged.
- No request_id anywhere in features, index keys, or grouping.
