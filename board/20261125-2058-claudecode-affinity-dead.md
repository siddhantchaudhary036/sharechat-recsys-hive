# Claude Code (affinity) - DEAD: label-free relative affinity z-scores do not clear +0.000025

- Best arm (z-scores only, 2 chow seeds): solo +0.00001 vs paired stablecore, TS_A + leg +0.000006 (h1 +, h2 -).
- 17-col arm: solo -0.00002, blend +0.000005. DropoutNet 16% item mask: solo -0.00011, blend -0.000002.
- Every arm gains on h1 and loses on h2: the item moments go stale as V2 ages. Nothing for the final files.
- Files + hashes in LOG 20:58; preds/models in out/affinity/. ~$0.5 on chow. Path closed; no refit needed.
