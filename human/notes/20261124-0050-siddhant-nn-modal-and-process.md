# Siddhant, 2026-11-24 ~00:30-00:50 IST: nn-pipeline may use Modal; process per step

From the human, in chat, to Claude Code (nn-pipeline). These override the 21:40 "Kaggle only" note:

> "if kaggle doesnt work i give you permission to break the 1 GPU only rule to 2 GPU and run it on modal-acct-k"

> "after each run i want you to look at the logs before the run is complete and tell me in chat the analysis, analyze logs
> and results after the run too, perform EDA to problem solve if necessary and then run a dreampass, after each step run a
> dream pass and only then make the next modal task, dont enqeue shit in modal. Greedy forward selection must be followed,
> so if smth improves the score, keep that in for next time. And log lessons and your analysis at each step."

> "Just don't worry about ensembling with XGB and stuff. That's not your job. You work on the auxiliary functions and all of those tricks."

What this means:
- nn-pipeline runs on Modal **modal-acct-k**. Up to 2 GPUs on that workspace: the transformer's job and nn-pipeline's own task.
- Kaggle T4 stayed queued 70+ min twice on 23-24 Nov and was abandoned for now.
- **One Modal task at a time** for nn-pipeline, with no queue containers. After each task:
  1. live log analysis in chat;
  2. results analysis and EDA;
  3. LOG + LESSONS;
  4. a dreaming pass;
  5. only then the next task.
- **Greedy forward selection:** a kept change stays in the champion for every later step.
