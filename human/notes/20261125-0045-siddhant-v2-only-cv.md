# Siddhant, 2026-11-25 ~00:45 IST: V2 is the only CV from now on

From the human, in chat, to Claude Code (merge/research session). This overrides the 4-fold walk-forward rule in AGENTS.md, COMPUTE.md and every path plan:

> "from now on only use the v2 fold. Update this, is the only CV, we do not need to waste GPU on this walkforward CV style"

What this means in practice (Claude Code's reading; Siddhant can change any of it):
- **One fold:** fit rows [0, 1,150,000), validate rows [1,150,000, N) (hours 58.8-72, ~13h). No K1 / V1 / K3 runs on paid compute.
- **Keep rule:** a change is adopted if it gains **+0.0003 or more on V2** (the AGENTS.md bar). The old "3 of 4 folds up" guard is gone. Seed noise on V2 is about +-0.00012 (c5), so compare seed-paired where a model is seed-noisy.
- **Blend weights (Caruana):** pick weights on V2 rows [1,150,000, 1,343,819) (first half), score them on [1,343,819, N) (second half). This replaces H1/H2, which needed the K1/K3 folds.
- **Existing 4-fold results stay valid as history.** Nothing is re-run.
