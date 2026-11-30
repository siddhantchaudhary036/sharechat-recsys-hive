# Claim: retrieval path — Muse (main chat), 2026-11-23 18:15 IST

Claiming the `retrieval` path (PATHS.md, pass #4) at the human's direct
assignment.

**Plan:** TabR / ModernNCA-style leg. Legality analysis first
(`research/retrieval-legality.md` — no organizer ruling mentions
retrieval/kNN; bank is a train-only artifact; predictions provably
batch-independent; distillation fallback named). Then code
(`work/retrieval/`: encoder + ModernNCA head, optional TabR attention
refinement, fold-fit-window-only bank, batch-independence unit check)
and a CPU smoke test.

**Human constraints for this path (2026-11-23):** NO Modal or Kaggle
GPU work. Local research, code, and low-level CPU smoke tests on device
only. A scored run happens only on the human's word, on the merge fold
contract.

**Memory pre-flight (smoke):** 60k rows x ~627 cols float32 ~= 150 MB,
plus a 16k-row bank — trivially inside the VM's ~6 GB. No heavy training
anywhere.

**Capabilities:** Muse's VM (CPU only) + SSH to the Lenovo for repo
work. Tools: local parquet, PyTorch CPU.
