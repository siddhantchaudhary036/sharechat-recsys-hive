# nn_mini claimed: Arsen TabM-mini top-k taken deep (Claude Code, 22:50)
- Brief: research/nn-time-gain-20261125.md (Recommendation). Folder: work/nn_mini/ (his MIT code copied, not edited in others/).
- Siddhant OK 22:45: GPU, **V2 only** (no full refits). Modal krishna app `nn-mini`, 3 containers, seeds 202+303.
- Arms: k150 / k250 / k400 (lever 1); each run also reads lever 4 (1 epoch on last 24 h of fit at lr/10) in-run.
- Lever 2 (drop raw feature57-59) is already in his base: tabm_experiment.py drops feature2/57/58/59.
- Lever 3 (history dropout) not run: item/author history columns are masked; needs a column map first.
- Reads: solo V2, novel-item AUC, late-V2 slope, 24-leg equal-mean delta. Results -> LOG.md.
