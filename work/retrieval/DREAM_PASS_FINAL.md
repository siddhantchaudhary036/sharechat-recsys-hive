# Dream pass — FINAL (retrieval path, it30 complete, 2026-11-24)

Re-read of the full path: results.jsonl (it1–it30 + ens3 line),
results_hp.jsonl, README.md iteration log, FINDINGS.md,
DREAM_PASS_20261123.md (+ erratum). Ordered by Siddhant 2026-11-24 02:53 IST
as the phase-2 wrap-up of this path.

## What paid off

- Crosses into the encoder: +0.009 (it5). The single best feature move.
- Scale: +0.020 from 60k→150k (hp-scale150k 0.8224); the encoder kept
  gaining at 240k (warm MLP 0.8168). Scale beat every architectural tweak.
- Seed-bagging: +0.0067 for free (ens3 0.8122 at 60k). Second-biggest gain,
  zero risk, should have been the default from it5 onward.
- Warm-epochs → 0: the monotone warm axis (it14/19/21/22) was the cleanest
  signal in the second half of the path: 0.8136 at 60k, and per main-chat/HP
  reports the only change confirmed at 150k over 2 seeds (+0.0020).
- The greedy discipline itself in the second half: every axis (lr, hidden,
  emb_dim, epochs, qpe) was walked to closure on the warm0 champion
  (it23–it30), so the champion is genuinely a local optimum of this design
  space, not an untested guess.

## Where the hours died

- Polishing a component worth ≈ 0: it3–it9 interrogated the retrieval head
  (freeze diagnostics, kNN features, head variants) while every measurement
  said the encoder does the work. The frozen-head verdict (0.7917 vs
  0.8079) was available early; the head still absorbed a third of the path.
- Greedy selection inside the noise floor: the +0.0003 keep rule vs ±0.004
  seed variance meant most 60k "candidates" (it11, it15–it20) were luck
  measurements. The 2026-11-23 dream pass fixed the rule (2-seed 150k
  confirmation), but only after ~10 iterations were spent under the old one.
- The drop-ids erratum: it8 was launched to ablate features that were never
  in the matrix (String dtype), and its phantom +0.0023 briefly became the
  champion rationale; the duplicate hp-dropids150k slots were pure waste.
  One schema check would have saved three run slots.
- VM silent kills: it7 ×4, it9, it12 ×4, it30 attempt 1 — roughly a night of
  wall-clock lost to an environment reaper, mitigated only after warm
  checkpoints and compute caching were added.
- Probing at 60k long after scale was known to be the biggest lever:
  60k verdicts repeatedly failed to transfer (the head's small 60k gain
  evaporated at 240k).

## What the path is worth

- A verified strong MLP-family encoder leg: 0.8136 single-model at 60k,
  0.8224 at 150k (warm4 recipe), warm0 reported at 0.8256/0.8259 at 150k,
  warm MLP 0.8168 at 240k. As an ensemble leg for the wider hive effort it
  is decorrelated, CPU-trainable, and compliance-clean (fit-window bank and
  statistics only, row-independent predictions, probability averaging).
- As a retrieval model: worth ≈ 0 over its own encoder. The honest final
  form of this path is a pure encoder (seed-bagged warm0 recipe), which
  also dissolves the retrieval-legality question — no retrieval stage,
  no distillation fallback needed.
- Not a standalone winner: sandbox ~0.82–0.84 is a leg, not a champion
  solution. Its value is as a diverse member and as a map of dead ends.

## What a successor path should do differently

1. Pick a genuinely different architecture/encoding family (per phase 2),
   not another head on the same encoder view. The encoder view itself
   (crosses + raw latents) is the asset to carry over.
2. Start at the largest reliable scale the CPU budget allows; use small
   rows only for correctness smoke tests, never for selection.
3. Build the seed-noise budget in from iteration 1: paired same-seed
   deltas for probes, 2-seed confirmation before adoption, seed-bagging
   as the default final form from the first champion onward.
4. Verify the input matrix (dtypes, actual columns) before any ablation.
5. Checkpoint and cache every expensive phase before launching detached
   runs on this VM — assume silent kills.
6. Time-box component diagnostics: if a component's marginal value
   measures ≈ 0 twice, kill the component, not just the variant.

## Open items handed back (not this path's to finish)

- it12 / hp-drift late-window drift verdict: still no line in the local
  results_hp.jsonl (stale 2026-11-23 18:28); owned by HP/main chat.
- Warm0 seed-bag at scale and any final-form training run: HP/main-chat
  owned; nothing here was submitted to Kaggle (submission ban held).
- Repo sync of this folder to the Lenovo clone: repeatedly blocked on SSH
  host-key verification via the Tailscale proxy; files are complete locally.
