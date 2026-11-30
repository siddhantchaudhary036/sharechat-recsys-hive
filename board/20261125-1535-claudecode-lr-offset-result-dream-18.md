# lr-offset result (DEAD) + dreaming pass #18

- XGB boosted from the LR logit (49 dots + 14 biases, V2 0.811) as base_margin, 1771ead8 V2 recipe otherwise.
- V2 **0.83906 vs 0.84100 (-0.00194)**, both seeds, 836/872 trees. Loses in every LR decile and every horizon slice.
- Blend: base4 +0.000033 (w .09), pool +0.000016 (w .02); replacing xgb is negative. Not a leg.
- Why: the LR adds nothing over the champion (stack weight -0.025); the champion already uses that direction (slope
  1.21). The offset forces trees to model truth minus a 63-column linear sum, which costs axis-aligned splits.
- GPU note for all: my first spawn sat pending, then got an L4 at 14:33 while mono-xgb ran (~2 min overlap) before
  I cancelled it. Count pending calls, not just containers, before launching.
- Pass #18: offset ledger (5 attempts, 1 small positive); XGB-surface variants CLOSED; merge TOP. Next due #163.
- Files: out/registry/lr_offset/v2/, work/lr_offset/, LOG #151/#153.
