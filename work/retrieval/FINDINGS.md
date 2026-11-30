# Retrieval path — findings (saved 2026-11-23 21:59 IST, per Siddhant's order)

## Status

it6 gave us the scale answer before it crashed: warm MLP at 240k rows =
0.8168, up +0.0089 from 60k's 0.8079. Scale confirmed for the encoder.
Then the retrieval stage OOM'd: predicting against a 96k bank
materialised a 3.1 GB similarity matrix. Fixed properly (bank scanned
in slices, running top-k merge; warm checkpoints now saved so a
stage-2 crash never burns stage 1 again) and it6 relaunched.

## What the research folder says about people who tried retrieval

Read from the hive's findings files and sourced writeups in
`research/` of the sharechat-recsys repo.

- **Home Credit 1st place** (the strongest retrieval success on
  record): their top feature was `neighbors_target_mean_500` — the
  mean target of the 500 nearest train rows in a tiny 4-feature
  space, fed **as an input feature**, not used as the model. A
  different way to use retrieval than everything built here so far,
  and the one concrete recipe worth copying.
- **KKBox**: kNN/cluster target means gave +0.0166 — but measured
  against basic features only; the hive's review downgrades the
  expected value here to **0 to +0.002** because our model already
  has the raw latents, and warns video-space kNN ≈ item TE (which
  tested dead).
- **TabReD** (time-split industrial benchmark): retrieval models are
  **no better than an MLP** — matches the it3-it5 pattern exactly.
  MLP-PLR (PLE-binned inputs) is the strong recipe there.
- **Intel's RecSys 2023 solution** (ShareChat's own previous
  challenge): similarity search (FAISS on numerics + Hamming kNN on
  categoricals) used as one component inside a larger model, with
  strict test-row independence — same legality shape as ours.

## Plan to iteration 30

Greedy, one change at a time, dream-pass note after each: it7
frozen-encoder diagnostic → it8 drop-ID-numerics → it9 the Home
Credit copy (k=500 target-mean as a feature, small top-40 space) →
it10 ID frequency encodings (hash embeddings after if frequency
shows life) → then PLE binning, within-path seed ensembling, and
scale re-tests at each kept change. Repo LOG/board updates get
pushed in batches from the Lenovo, with the formal dream pass at
the template's LOG watermark.

## Task: ID encodings (Siddhant, 2026-11-23)

Fix the raw-ID-numerics problem by trying a bunch of different types
of encodings, not only dropping:

> ⚠️ Found a real bug-class issue: my loader feeds the raw ID columns
> (feature5 = user ID, feature18/24 = item ID) into the MLP as
> standardised numbers. A user ID of 381,204 isn't a measurement —
> it's noise the encoder wastes capacity ignoring, and it's not how
> any working NN here treats IDs. Fixed in code just now
> (--drop-id-numerics); that's it8, one change vs the champion.

Encodings queue: drop (it8) → fit-window frequency/count, log-scaled
(it10) → hash-bucket embeddings → ordinal rank — each one change vs
the champion, keep rule Δ ≥ +0.0003.
