# Blend path lessons — DCN-v2 champion x TabM c5

## The verdict, with numbers

- c5 (TabM) solo, 4-fold mean: **0.83949** (K1 0.83848, V1 0.83882,
  K3 0.84030, V2 0.84034).
- DCN fixed-epoch 2-seed bag solo (it6, `--take-epoch 5`): K1 0.83384,
  V1 0.83436, K3 0.83625, V2 0.83608 — mean **0.83513**, i.e. −0.00435
  behind c5, at Pearson correlation 0.9575–0.9660 with c5.
- Equal-weight logit blend (it6, clean protocol): mean 0.83903,
  **Δ −0.00045, 0/4 folds up**. Equal weight is dead: a leg this much
  weaker and this correlated can only drag the champion down.
- Weight transfer (it6wt): every rotation fitted w=0.20 on the other
  three folds; held-out Δ mean **+0.00028, 4/4 folds up** (prob-space
  +0.00029). Direction is real, magnitude is **below the +0.0003 keep
  bar** — the blend is NOT adopted by this path. Whether the DCN leg
  enters the final merge is the merge owner's held-out Caruana
  decision, not this path's.

## The epoch-selection correction (the expensive lesson)

it1–it3 saved each DCN run's BEST epoch on the same valid rows the
blend was scored on, while c5's preds are fixed-epoch. Measured bias:
~+0.0002 on the DCN solo. That was the same order as it4's borderline
keep-rule pass (+0.00030) — which did not survive re-measurement on
fixed-epoch preds (+0.00028). Any margin within ~0.0003 of a threshold
measured under asymmetric epoch protocol is not a result. All later
runs used `--take-epoch 5`; oracle-epoch numbers are screens at best.

## Screens it7–it10 (all V2, seed 0, fixed-epoch; all negative)

- it7 hidden 256: solo 0.83527, blend Δ −0.00077. Capacity is not the
  deficit at hidden 128.
- it8 crosses-off: solo 0.82945 (−0.0063), correlation fell to 0.9264
  but blend Δ −0.00216. Decorrelation bought by amputating the leg
  costs far more than it pays — never buy decorrelation at the cost
  of leg strength.
- it9 dropout 0.2: solo 0.83604 (+0.00029 single-seed) but correlation
  rose to 0.9673; blend Δ −0.00062.
- it10 lr 0.002: solo 0.83536, blend Δ −0.00074.

No single-axis change (capacity, crosses, dropout, lr, epochs, seed
bagging) moved the DCN solo enough to matter. The solo gap (−0.0044)
at ~0.96 correlation is structural for this leg pair: the DCN sees
essentially the same surface as TabM and is simply weaker on it.

## What the DCN leg is worth

As a standalone blend partner for c5: at most ~+0.0003 at w≈0.20,
sub-threshold on clean protocol. Its remaining value is as a diverse
candidate in the merge owner's Caruana pool — a held-out greedy
selector can price that diversity honestly, which a fixed-weight
blend cannot. That is why it was delivered as a merge-entry package
(fold bags + full-train test preds) rather than as an adopted blend.

## Transfer mechanics worth keeping

- Direct scp VM→Lenovo through the Tailscale proxy truncates files
  at ~0.5–0.8 MB (sometimes to 0 bytes while reporting success).
  Chunked delivery (400 KB) + per-file sha256 verification on the
  Lenovo caught every truncation, including one 0-byte chunk in the
  final CSV delivery.
- HP full-train fit (1,537,638 rows, 724 dims) ran in ~351 s/seed on
  CPU with TORCH_THREADS=4 and no memory trouble — the fold-fit
  memory pre-flight generalised.
