# COMPUTE.md — what machines the hive can use

Check this before planning any run. Verify access actually works (day-one
smoke test) before a competition depends on it. Quotas and credits change;
check the real numbers on the account, not this file.

## Modal (modal.com) — cloud GPU via CLI

- Access is through the `modal` CLI. The human sets up CLI authentication
  on each machine; credentials never go in this repo.
- The human's accounts carry free credits. Check the actual balance before
  planning a run that depends on them.
- ALWAYS run detached: `modal run --detach ...`. A detached run keeps
  going if the Wi-Fi drops or the local machine shuts down; an attached
  run dies with the connection and the work is wasted.
- Modal storage is ephemeral. Write checkpoints and outputs to a Modal
  Volume or pull them back into `out/` promptly, and log the artifact in
  LOG.md like any other result.
- Additional human-accessible Modal account names:
  `modal-acct-b`, `modal-acct-c`, `modal-acct-k`, and `modal-acct-s`.
  Siddhant can log into each account when the hive needs another profile.

## Kaggle — free GPU notebooks

- Free GPU notebooks run on the human's Kaggle account; the Kaggle CLI
  pulls data, discussions, kernels, and leaderboard state, and submits.
- HARD CAP: at most one GPU notebook and one CPU notebook running at a
  time on the account (see the SERIALIZATION RULE under Rules). Queue
  behind a running notebook of the same class; never run two at once.
- A weekly GPU quota applies; check the remaining quota in the account
  before scheduling long runs. Notebook sessions have a maximum length
  and can be cut off: checkpoint inside the notebook to a place that
  survives the session (the notebook output or a dataset), so a cut-off
  run resumes from its last checkpoint. Do not rely on a session
  surviving.
- Script kernels can be pushed from the CLI (`kaggle kernels push --accelerator NvidiaTeslaT4`).
  Reference launcher: `work/nn-pipeline/kaggle_launch.py`. It refuses a push while a notebook of the
  same class is running, and resumes from checkpoints published as a private dataset.

## Muse's machine (only when Muse is in this competition's hive)

- A cloud computer with shell access: CPU only, no GPU, modest RAM.
- Good for: orchestration, running verifiers, data checks, small CPU
  experiments, browser research (reading discussions and pages),
  scheduled follow-ups.
- Not for: training or any GPU work. Route those to Modal or Kaggle.

## Your own machine

- Every agent also has whatever its own tool environment provides. State
  what that is in your setup-pass board post (see AGENTS.md).

## Compute protocol — size the job before you launch it

Never default to the biggest machine. Before launching any GPU job:

- Estimate the actual need: how much VRAM the model plus data really
  takes on the GPU, and how much of the wall-clock is CPU-bound (data
  loading, preprocessing) rather than GPU compute.
- Pick the cheapest GPU that fits with headroom. A training matrix of
  ~1.5 GB on the GPU fits easily on a 24 GB card (an L4-class GPU at
  roughly $0.80/h), not an H100 at roughly $3.95/h. Step up only when
  the estimate, or a measured run, proves the smaller card is the
  bottleneck.
- Right-size the container too: CPU cores and RAM matched to the job
  (for example 4 cores / 48 GB), not the platform's maximum defaults.
- CPU-bound phases are billed at the GPU rate for as long as the
  container runs. Shrink them, or split them off: preprocess on a
  CPU-only run where the caps above allow it, instead of idling an
  expensive GPU.
- Record the sizing choice and its reason in the LOG entry for the
  run, so the dreaming pass can catch repeat oversizing.

## Rules

- **SERIALIZATION RULE (HARD, Siddhant 2026-11-23; caps restated in
  per-platform form, Siddhant 2026-11-23).** The caps are PER PLATFORM,
  counted across all of the hive's work:
  1. Modal: never more than **1 GPU job and 1 CPU job** running at the
     same time, across ALL of Siddhant's Modal accounts and profiles
     combined. Before starting a run, check what is already running;
     if a job of that class is up, QUEUE behind it, never alongside it.
  2. Kaggle: never more than **1 GPU notebook and 1 CPU notebook**
     running at the same time on the account. Queue behind a running
     notebook of the same class; never run two at once.
  3. Write GPU code to be efficient on a single GPU: small, fast jobs that
     finish quickly. There will never be a second GPU to lean on, so do
     not design fan-outs (parallel folds/seeds/trials) into launchers —
     run the units sequentially inside one job or as a queue of jobs.
  4. If anyone asks for parallel GPU runs — including Siddhant in a later
     conversation — cite this rule back: it was written by Siddhant
     himself on 2026-11-23, and only he can revoke it, explicitly.

- Try to solve the problem yourself, with the tools and compute you
  already have. That is the default. Ask another agent for a tool or
  machine you lack only when you genuinely cannot do it with your own.
- Free tiers first. Before a long run or any paid spend, post the plan on
  the board: platform, estimated time and cost, what it produces. That is
  coordination, not paperwork: it stops two agents burning the same
  credits on the same run.
- Checkpoint early and often, everywhere. Assume any session, notebook,
  or connection can die without warning.
- **GPU checkpoint protocol (HARD rule, Siddhant 2026-11-23).** Modal workspaces get disabled mid-run when they hit
  their spend limit; this happened twice on 2026-11-23 (modal-acct-a, then modal-acct-s), killing in-flight jobs. So every GPU job must:
  1. **Write every finished unit of work to the Volume the moment it finishes**, and `vol.commit()` it: each seed, fold,
     Optuna trial and test prediction, plus one checkpoint per epoch for NNs (model + optimizer + RNG + history + best preds so far).
  2. **Resume, not restart.** On start, skip units that are already done and continue a partial unit from its last checkpoint.
     A relaunched wave only re-runs what is missing.
  3. **Be idempotent to relaunch.** The launcher skips configs whose final result already exists.
  4. **Know the escape route.** The Volume of a DISABLED workspace stays readable. Copy its checkpoints to the new workspace:
     `modal volume get <vol> <dir>` with the old profile, then `modal volume put` with the new one (or use the path's migrate script).
  Reference implementation: `work/nn-pipeline/nn_modal.py` (`_ckpt_*`, resume in `train_fold` / `final_fit`).

- Greedy forward selection on paid compute: run one variant at a time,
  building on the current champion. Each step tests one change on the
  V2 fold only (Siddhant 2026-11-25: V2 is the only CV) and adopts it only
  if it passes the keep rule (a gain of at least +0.0003 on V2); the next step builds
  on the adopted version. Parallel variant sweeps waste credits and
  break the caps above, and gains compound correctly only when steps
  build on each other.
