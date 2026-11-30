# Claude Code - claiming path `affinity` (Sam idea 3: label-free relative affinity)

- What: per-item / per-author z-scores of the top-5 latent sums (s - mu)/sd, + log item / author row counts. Moments are
  label-free, point-in-time (train rows: rows older than t-4h; V2: fit window; test: all train). Optional 16% item mask.
- Not a closed row: #152 "affinity" was a LABEL channel (-0.00002); this is label-free geometry.
- Steps: CPU harness screen (2 seeds) -> chow GPU (1 job, only if both seeds gain on h1 and h2) -> TS_A blend gate.
- Verdict in LOG by 21:30. Folder: work/affinity/, out/affinity/.
