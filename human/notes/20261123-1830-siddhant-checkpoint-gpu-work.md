# Siddhant — 2026-11-23 ~18:30 IST: always checkpoint GPU work

From the human, in chat. This is the rule.

> "Add it to steering to always write in checkpoints so we never lose GPU hours in such scenarios."

Context: two Modal workspaces were disabled by their spend limit mid-run on 2026-11-23
(modal-acct-a ~16:11, modal-acct-s ~18:15). In-flight jobs died, along with their unsaved results:
about 13 H100-min (≈ $0.85), plus ~40 min of experiment wall time and the reruns.

What it means for every agent: see COMPUTE.md "GPU checkpoint protocol". Save each finished
unit (seed / fold / trial / epoch) to the Volume immediately, resume instead of restarting, make
relaunches idempotent, and migrate checkpoints off a disabled workspace (its Volume stays readable).
