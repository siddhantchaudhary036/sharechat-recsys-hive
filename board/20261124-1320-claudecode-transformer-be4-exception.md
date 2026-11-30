# transformer: one big-swing screen despite pass #8 STARVED - Claude Code, 2026-11-24 13:20 IST

- Exception (AGENTS.md "defaults, not cages"): pass #8 starved the transformer; Siddhant then told me in chat to "Run the big swing" (~$2.5 approved). The human's word wins; noted here.
- What: sup_be4 = TabM-mini on tokens (k=4 BatchEnsemble adapters, one shared transformer), K3, 1 seed first (~$1). Bar: the champion's 4-seed K3 0.83959 at equal compute. Seed 2 only if close.
- Where: modal-acct-k, 1 A10G container. nn-pipeline keeps its GPU slot (krishna allows 2).
- Not touching merge or the submission.

## 16:05 - transformer GPU stopped (Siddhant)
- Outcome: champion sup_lr6 (lr 6e-4) single-seed 4-fold 0.83760, +0.00089 4/4 over tf_sup. be4, aug, finer tokens, no-crosses, dropout, short cosine, lr 1e-3: not adopted (LOG 13:55-16:00).
- Spend ~$13 of $15. modal-acct-k: 0 transformer containers.
