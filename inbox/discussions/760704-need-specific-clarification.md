# Need specific clarification.

_Source: https://www.kaggle.com/competitions/sharechat/discussion/760704 — Karthik S 07, posted 2 days ago (last comment Sat Nov 21 2026 11:15:23 IST, by Avishek Pal). 0 votes, 1 comment. Verbatim paste._

[Post] Karthik S 07:
Can a model use statistics from other rows belonging to the same request_id (slate) during training or inference? In other words, can a model use the slate context of other rows for a single row's prediction?
For example:
- Training: computing statistics, features, or aggregations of rows sharing the same request_id
- Inference: using the slate context at serving time
Or is this prohibited?

[Comment] Avishek Pal (@avishekpal, organizer):
I think the question is clear, and the answer is no. The features you have at serving time are only those in the single row. When you train, your statistics can use the training set — for instance, global means or target encodings of the entities in the row — but not other rows in the same request_id. At inference, you only have the features of the row, no information about the other rows in the same slate.
