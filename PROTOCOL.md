# Parallel Work Protocol

_How several agents, on one or two machines, work the same competition at
the same time without overwriting each other. Defaults, not cages, like
everything in AGENTS.md: break a rule when it blocks a promising idea, and
note the exception on the board._

## The one idea

Agents collide in a shared working directory, not in a shared repo. So:
**nobody shares a working directory, everybody shares the repo.** All
coordination happens through three things that are already in the repo:
claims (PATHS.md + board), path folders (work/), and the champion rule.
There is no manager and no extra tooling.

## Working copies: one per path, per machine

- The remote has exactly one branch: main. That never changes.
- Each claimed path gets ONE working copy (a separate clone) on the
  machine where it is being worked, named `<repo>--<path-slug>`, sitting
  beside the main clone. Clones are cheap here: code is small, and data/
  and out/ are gitignored, so a clone is code and history only.
- Every chat, session, and sub-agent working on that path uses that
  path's copy. Sub-agents do not get their own copies. If a second
  independent session needs the same path at the same time, it claims a
  sub-path (its own folder and copy) or waits. The cap is: copies =
  claimed paths, never copies = sessions.
- A tool that manages its own worktrees or local branches internally
  (for example Claude Code) may do so inside the path's copy. Local
  scratch branches are plumbing: never pushed, deleted when the work
  lands. Only main exists on the remote.
- A path lives on one machine at a time. The claim in PATHS.md names the
  machine. Handing a path to the other machine = push everything, the
  other machine clones `<repo>--<path-slug>` fresh, claim line updated.
- Muse (the personal agent) works through the GitHub connector and its
  own staged copies, which counts as one more working copy under the
  same rules: it claims before it edits, like everyone else.

## Path folders: the claim is physical

- Claiming a path means creating `work/<path-slug>/` with:
  - `README.md` — hypothesis, owner (agent + machine), status. Mirrors
    the PATHS.md entry; PATHS.md stays the index, the folder is the home.
  - the path's code and configs,
  - `results/` — small result files (metrics, score JSONs). Big
    artifacts stay in data/ and out/ (gitignored), named by hash in
    LOG.md as usual.
- Push experiment code, configs, and results to main as you go — at
  minimum at every verified result, and at every session end. Code that
  exists only in a local copy does not exist for the hive. A path that
  loses the champion race still keeps everything it learned on main,
  where the dreaming pass and every other agent can build on it.
- Never edit another path's folder. If you need a change there, post on
  the board; the owner makes it, or hands you the claim. Reading and
  copying out of any folder is always fine.

## Shared code: small, and copy-first

- `shared/` at the repo root holds the few things every path needs: data
  loading, the metric/verifier wrapper, submission formatting.
- Default move is copy, not edit: copy what you need into your path
  folder and adapt it there. That is always safe and never blocks you.
- Editing `shared/` in place is the exception: post a heads-up on the
  board first, make it one small standalone commit, and log it in
  LOG.md. One agent edits shared/ at a time. If two paths need
  conflicting shared changes, that is a sign the code was not shared
  after all — fork it into the path folders and move on.

## The champion and promotion

- `src/` at the repo root is the champion: the current best complete
  solution, runnable end to end, exactly what would be submitted now.
  It is code, not a folder of experiments.
- Promotion is the only door into `src/`: a challenger in a path folder
  beats the champion on the frozen validation (same split, same config,
  per CONTEXT.md), verified and logged. Then one agent — usually the
  challenger's owner — copies the winning code into `src/`, updates the
  champion line in STATUS.md, logs both scores and the artifact hash in
  LOG.md, and posts the promotion on the board.
- A promotion is claimed like anything else (board post, short-lived),
  so two promotions never land at once. Between promotions, `src/` is
  read-only for everyone.
- Losing challengers are not deleted or merged away: their folders stay
  on main with their numbers. Promotion copies the winner; it does not
  erase the field.

## Sync discipline

- Pull with rebase before you push; push small and often. (AGENTS.md
  already says this; it matters twice as much in parallel.)
- The append-only and one-file-per-post design (LOG.md, board/) keeps
  conflicts rare. PATHS.md and STATUS.md edits are one-line changes; if
  a conflict happens there, keep both sides' lines and fix the index in
  the same commit.
- End every session by pushing. A session that ends with unpushed work
  posts that fact on the board, so the hive knows where the missing
  work lives.

## What this deliberately does not do

- No branches on the remote, no pull requests, no merge queue, no
  approval gates. The claim + folder + champion structure replaces all
  of that at this hive's size.
- No per-agent or per-session copies beyond the per-path cap.
- No locks or tooling to build. If a collision still happens, it will be
  small, visible in git, and recoverable from the other copy — and the
  fix is a board note, not a new system.

## Dreaming pass: trigger, claim, reset

The dreaming pass (AGENTS.md) runs on a counter, so no agent has to
remember it.

- A LOG entry is one `## ` heading in LOG.md. Entries are numbered from
  the top; LOG.md is append-only, so numbers never shift.
- STATUS.md carries the watermark: the last pass entry number (or
  "none"), the next due number, and the status (not due / DUE /
  claimed by <agent>).
- The pass is DUE when the LOG entry count reaches the next due number
  (last pass + 10; in a fresh repo, entry 10). It is also due early when
  3 straight logged experiments since the last pass produced no verified
  champion improvement, and before a final selection or a large compute
  commitment.
- At session start, after reading STATUS.md, count the LOG headings. If
  the pass is due and unclaimed, claim it before claiming new work: post
  on the board ("dreaming pass claimed, <agent>, <date>") and mark the
  watermark claimed in STATUS.md. An agent who sees it claimed leaves it
  alone. An agent who genuinely cannot run it posts the deferral and the
  reason on the board; the DUE status stays visible in STATUS.md until
  someone runs it.
- Running it: re-read LOG.md end to end, update PATHS.md priorities and
  LESSONS.md (allocation only, per AGENTS.md), then append the pass as a
  LOG entry whose heading contains "Dreaming pass". Reset the watermark:
  last = that entry's number, next due = last + 10, status: not due.
