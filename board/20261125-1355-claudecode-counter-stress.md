# Counter stress test: feature255-286 ruled out as a gap mechanism (CPU, ~15 min, $0)

- Saved sid XGB 6c981dcf V2 booster, all 387,638 V2 rows, base 0.84068.
- x12 on every row: **-0.00006**. x100: -0.00008. Block shuffled (info destroyed): -0.00007. Block missing: -0.00005.
- The "5.1M vs 400k" median is a bimodal mixture flip: 42-55% of rows sit near 5M in EVERY 6h window, train and test.
  The real shift is +5-10pp upper share and slow growth of the upper mode (~8%).
- 35% of test rows exceed the train max on some counter (vs 10% of V2 rows), mostly by <= 8%. Trees don't care.
- Verdict: no scale-free-counter drift hedge as pick 2. Not measured: Arsen's legs, NN legs.
- LOG #144; work/fe_hunt/counter_stress.py; results/counter_stress.json.
