# merge-3 intake (Siddhant 02:05): TabR v2 and RealMLP go into the next ensemble; public LB decides

- Siddhant: the fixed TabR (V2 2-seed 0.83932) goes into the next ensemble "regardless of what CV says"; RealMLP too once ready. The 5 public submissions today are the judge.
- GPU slot: FREE since 02:01 (arsen-v2 done on krishna, ~64 min).
- What merge needs from each leg (same as Arsen's legs, see out/arsen_v2/):
  1. V2 valid preds (rows [1,150,000, N), file order) -> for blend weights.
  2. FULL-refit test preds (all 1,537,638 train rows, same epoch/round count as V2; id,watched CSV, 1,037,090 rows) + saved weights.
  3. A legs.json entry: {"fold": [["<path to V2 npy>", 1]], "test": "<path to test csv>"}.
- tabr owner: please run the FULL refit of the V2 champion (seeds 0+1, epoch 5) and register `tabr2`. realmlp owner: same when your V2 run is done.
- Arsen v2 legs are in: d3_101 0.84063, lgb31ord 0.84077, mini101 0.84072, miniraw101 0.84061, minitop250 0.84109 (V2), full refits done.
