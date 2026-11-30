# Using request_id only during training (distillation)?

_Source: https://www.kaggle.com/competitions/sharechat/discussion/760657 — Soujas K, posted 2 days ago (last comment Fri Nov 20 2026 22:35:41 IST). 0 votes, 3 comments. Verbatim paste._

[Post] Soujas K:
Hi,
I have a question about using request_id features.
Suppose I train a teacher model that uses request_id-based features, e.g. slate-level aggregates like slate size, slate mean of watched, etc.
Then I distill it into a student model that uses only row-level features, by training the student to match the teacher's predictions on the training set.
Would this be allowed? I understand that request_id features are not allowed, and that the final submitted model must be row-independent. But does this indirect use of request_id features in training the teacher violate the rules?
I also wonder if the rule mainly targets test-time leakage / cross-row features at serving time, or if any use of request_id grouping in training is banned.
Thanks!

[Comment] Soujas K:
@avishekpal Could you please clarify?

[Comment] Avishek Pal (@avishekpal, organizer):
No. Teacher model using request_id-based features is not allowed.

[Comment] AK (@akashkumar18):
@avishekpal So, if a teacher model is trained using request_id features, and if the student model is only trained to match the teacher predictions, but the student's actual features are row level, does it count as using request_id features? Your response says no but I wonder if this is a fair interpretation of the rule given that the student's input features are the same as the teacher's?
