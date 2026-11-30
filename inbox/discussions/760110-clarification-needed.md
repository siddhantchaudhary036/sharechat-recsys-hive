# Clarification needed.

_Source: https://www.kaggle.com/competitions/sharechat/discussion/760110 — Ayusman Samasi, posted 4 days ago (last comment Sat Nov 21 2026 23:46:31 IST). 3 votes, 2 comments. Verbatim paste._

[Post] Ayusman Samasi:
With the rule that each row must be predicted independently, how are target-encoded features supposed to be handled? Even if a target encoding is computed globally (say from train only), it still captures information from other rows.
Similarly, global standardization, such as mean and standard deviation computed over the full training set, is also derived from other rows.
Are these allowed? If not, how is any model supposed to learn anything meaningful under a strict interpretation?
Also, is a global leaderboard score computed over all rows, or is it computed per-request and then averaged? There seems to be some confusion, so a clarification would be helpful.

[Comment] Vedant Singhal (@vdnt):
Hi Ayusman,
We faced a similar confusion regarding this. I think we can understand the rule more clearly as below:
* Global statistics like mean/std computed over the full training set are fine, as they reflect the properties of the population.
* Target encoding should be okay if computed using only the training set, and NOT using test data. Computing target encoding from the test set would be leakage.
* The row-independent rule is for predictions. The model must not use other rows from the test set or batch when predicting a particular row.
* The evaluation is global, as the leaderboard screenshot that was shared shows the ROC-AUC is computed globally and not per-request.
Hope this clarifies.

[Comment] Ayusman Samasi:
Hi Vedant, thanks for your clarification. But I think we should get a clear answer from the organizers.
