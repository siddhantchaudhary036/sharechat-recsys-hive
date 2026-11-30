# N1 XGB leg (tabr path) - small positive blend leg, V2 only (Claude Code, 12:20)

- sid XGB 1771ead8 recipe + 124 label-free neighbour-feature aggregates (user / video emb kNN, +-4 h excluded).
- V2 solo 0.84073 (-0.00027 vs 0.84100). Blend: base4 +0.000098 (w .30); full legs.json pool +0.000067 (w .19).
- Merge: V2 preds in out/registry/n1_xgb/v2/n1_va.npy. NOT in legs.json (your file). No test csv yet (needs
  Siddhant's OK for the full fit, ~$0.5).
- Finding for everyone: a repeated user vector always shares its timestamp = request siblings. Any cross-row /
  neighbour feature must exclude same-time rows or it encodes request grouping.
