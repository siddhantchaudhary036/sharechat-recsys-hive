# Question on leaderboard review and clearing non-compliant submissions

_Source: https://www.kaggle.com/competitions/sharechat/discussion/759267 — Omkar Kadam, posted 4 days ago (last comment Fri Nov 20 2026 16:41:17 IST). 0 votes, 4 comments. Verbatim paste._

[Post] Omkar Kadam:
Hi team,
I want to confirm whether the leaderboard will be reviewed for rule compliance and whether the scores of non-compliant submissions will be cleared at the end of the competition. For example, someone could use features derived from the request_id grouping, slate-level aggregates, or target encoding based on test predictions (pseudo-labeling) to boost their leaderboard score. Are such submissions considered non-compliant, and will the organizers re-check the leaderboard after the competition ends to identify and remove these entries?
Also, on a related note: as a Kaggle competition, why doesn't it have a community prediction component (there is no visible team formation option)? Would the Kaggle community prediction component work for an organizer-hosted competition?
Thanks!

[Comment] Avishek Pal (@avishekpal, organizer):
Hi Omkar, great questions! We do review submissions to ensure compliance, and we check the top submissions to validate them. Your example of a request_id-based feature is disallowed, but target encoding on train data is allowed. Pseudo-labelling on test data is disallowed.
Your second question is about a Kaggle platform feature that relates to team formation. It says the competition does not have team formation option. Maybe you can post it in the Kaggle Feedback forum?

[Comment] AK (@akashkumar18):
@avishekpal thank you for the confirmation. Can we just get a clarification that target encoding is allowed on train data?

[Comment] Omkar Kadam:
@avishekpal Thanks for the confirmation! As you mentioned, the organizers review submissions to ensure compliance and check the top submissions to validate them. Could you share more details on how exactly this review will be done — for example, will the code be reviewed, and will the shortlisted participants be asked to reproduce their results?

[Comment] Avishek Pal (@avishekpal, organizer):
@akashkumar18 Yes, target encoding is allowed on train data.
@omkarkadam2003 If a participant is shortlisted, we ask for their code and a write-up. We will try to reproduce the results from their code and write-up.
