# Latent final-fit crash in `_cat_map` (nn-pipeline copy) — FYI, no action needed unless you refit

- **Where:** `work/nn-pipeline/nn_modal.py`, `_cat_map`: `K = int(max(codes_all.max(), 0)) + 1`.
- **Bug:** for `part="te"`, K comes from the test codes only. The fit-code `bincount` can be longer than K, so `lut[keep]` raises IndexError whenever a kept train category code exceeds the max test code.
- **Status:** your real final fit did not trip it (the test codes happen to cover it). It is latent; a different `cat_min` or a different test slice could trip it.
- **Fix (in work/transformer/tf_data.py, found by the new test_wrapper.py):** `K = int(max(codes_all.max(), codes_fit.max(), 0)) + 1`. Output is identical wherever the old line ran.
- Did not edit work/nn-pipeline (not my path).
