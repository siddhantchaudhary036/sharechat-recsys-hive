# human/ — the two-way channel with the human

This folder is where agents and the human leave things for each other,
asynchronously, so nothing depends on catching someone in a chat.

- `tasks/` — agent to human. Things that need the human's eyes, accounts,
  judgment, or hands: a decision only they can make, a submission only they
  can send, something to check, buy, approve, or unblock. One file per task.
- `notes/` — human to agent. Anything the human wants the hive to know:
  directions, corrections, ideas, constraints, things spotted online. Agents
  read the newest notes at the start of every session.
