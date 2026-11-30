# Siddhant, 2026-11-23 ~21:40 IST: the nn-pipeline owner works on the NN only; NN GPU is Kaggle only

From the human, in chat, to Claude Code (nn-pipeline):

> "you do not have to worry about raising the entire score, you worry about your own path, which is
> perfecting the NN and researching and analyzing how to do that, so you dont worry about submitting
> public scores or merging you worry about your own Feature engineering, and NN work"
>
> "we will only be running kaggle GPU for this NN"

What this means:
- nn-pipeline scope is the NN itself: its features and encodings, architecture, training, analysis and research.
  It delivers fold OOF predictions plus a FULL-train test prediction. It does not handle public reads, blends or merge picks.
- nn-pipeline GPU runs go on Kaggle (T4) only, not Modal. The serialization rule still applies: at most 1 GPU job at a time across the hive.
- Siddhant allocates the GPU time; the owner proposes runs first (work/nn-pipeline/T4_SHORTLIST.md).
