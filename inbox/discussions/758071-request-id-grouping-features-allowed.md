# Are features derived from request_id grouping (e.g. number of rows per request) allowed?

_Source: https://www.kaggle.com/competitions/sharechat/discussion/758071 — Pardheev Krishna, posted 8 days ago (last comment Sun Nov 15 2026 23:22:27 IST, by Avishek Pal). 0 votes, 9 comments (thread page header reads "6 Comments"). Verbatim paste._

[Post] Pardheev Krishna:
Hi team,
We would like to ask a clarification question about the rules:
Are features derived from request_id grouping (e.g. number of rows per request) allowed? We have heard conflicting information about the rules, as different interpretations of the rule could significantly impact the leaderboard scores.
Thanks!

[Comment] andy right (@andyright):
Request_id grouping is not allowed as per rules

[Comment] Avishek Pal (@avishekpal, organizer):
@pardheevkrishna Thank you for reaching out. Features derived from request_id grouping are NOT allowed. This is to ensure a fair competition and maintain the integrity of the competition.

[Comment] Vishnu Nair 22 (@vishnu):
@avishekpal In what situation is the usage of request_id allowed? For example, if a request_id has only one row, then it would be OK to use the request_id as a categorical feature? If the request_id is used as a categorical feature, it is not a cross-row feature, since it is within the row. In fact, the request_id is a feature of a single row, so it should be allowed.

[Comment] Avishek Pal (@avishekpal, organizer):
@vishnu Using request_id as a categorical feature is not allowed. The request_id identifies a single request, and it is also used to group rows, so it is not allowed as a feature.

[Comment] ysaraf (@ysaraf):
@avishekpal Is the request_id provided as a feature column in the dataset? If so, is it safe to use it as a feature, or does it count as a cross-row feature? I can't see the column names for any of the features, so I can't tell whether request_id is a feature column.

[Comment] Pardheev Krishna:
@ysaraf There is a column called request_id, which is not masked. As it is named request_id, and not feature1, feature2, etc, it is clear it is a request identifier. I understand that it is not a category or a group, but it is a request identifier. I was just asking about that.

[Comment] ysaraf (@ysaraf):
@pardheevkrishna Is there an actual column called request_id in the dataset? If so, is it safe to use it as a feature, or does it count as a cross-row feature? I can't see the column names for any of the features, so I can't tell whether request_id is a feature column.

[Comment] Avishek Pal (@avishekpal, organizer):
@pardheevkrishna Yes, there is a column called request_id. But it is not allowed to use it as a feature, since it is used to group rows.

[Comment] Pardheev Krishna:
@pardheevkrishna So, is it safe to use the request_id as a feature, if it is used to group rows, as a categorical feature? I believe it is not a good idea to use it as a feature, as it is used to group rows, so it is not allowed as a feature.
