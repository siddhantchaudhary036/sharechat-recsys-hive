# Prize-eligibility compliance checklist

_Every path must pass every line before a submission counts as a challenger. Sources: `inbox/rules.md`, Overview "Important Note" (`inbox/misc/kaggle-overview.md`), organizer answers in `inbox/discussions/` (Avishek Pal, ysaraf)._

## The one rule everything hangs on
Predict each test row **independently**, using only information reliably available at serving time: the features in that row, or features derived from that row alone. Cross-row information = prize-ineligible, and top submissions are code-reviewed for exactly this.

## Allowed (organizer-confirmed)
- Any feature that comes inside the row, including precomputed history aggregates the dataset itself provides (759936).
- Statistics computed on the TRAIN set only: global means/stds, target encodings (train-only, OOF for validation honesty) (759267, 760704).
- Learning from public notebooks/forums — code shared to all participants is explicitly OK (Rules §5d). Both public notebooks are Apache 2.0; provenance in `others/*/SOURCE.md`.
- External data/models only if public, free, and equally accessible to all participants (Rules §B5).

## Banned — never in a submitted pipeline
- `request_id` as a feature, in any form — categorical, grouping, slate size, slate aggregates (758071, 760704).
- Any cross-row feature at inference: aggregates over the same user/post/request computed across dataset rows, slate context (760704).
- Rank / percentile transforms over a batch of predictions — a row's output must not depend on other rows' outputs. Blend by probability averaging only.
- Pseudo-labelling on test rows (759267); any statistic computed on test data.
- Teacher→student distillation where the teacher used banned features (760657).
- Using another row's prediction to influence a row's prediction.

## Process rules that also decide prizes
- Shortlist = private LB + **reproducibility** + compliance (758976). Shortlisted teams hand over code + write-up; organizers re-run it. So: every submission's code must be committed, runnable end-to-end, and logged in LOG.md with its hash.
- Winners must deliver training + inference code capable of regenerating the winning submission, plus a methodology description (Rules B(7)); winning code is open-sourced and licensed non-exclusively to the sponsor.
- No private code/data sharing outside the team (Rules §5d, §6a). Public-forum sharing is fine.
- Competition data never goes into publicly shared code/notebooks/repos (Rules §4c). This repo stays private; no data files in git.
- Eligibility gates: India-based, registration form completed, ≤5 submissions/day, ≤2 final submissions, top-3 must attend the 5 Dec finale in Bangalore in person.
