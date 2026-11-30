# Question on request_id usage and row-level baseline

_Source: https://www.kaggle.com/competitions/sharechat/discussion/759936 — SUMANJALI SEGU, posted 5 days ago (last comment Wed Nov 18 2026 11:46:41 IST, by Avishek Pal). 0 votes, 1 comment. Verbatim paste._

[Post] SUMANJALI SEGU:
Dear Team,
Thank you for the overview. I have a few questions:
1. Does the rules prohibit using request_id features, such as the average watched values for the same request_id? The dataset description states that these are row-independent and use only features from a single row. However, some features in the dataset may be precomputed aggregates from the user's history or the video's history. Is it okay to use these features even if they are aggregates from other rows, since they were given as part of the row?
2. How do we know whether the feature columns in the dataset are aggregates or not? The column names are masked, so there is no way to know.
3. If a model is evaluated at serving time, will it be asked to predict for a single row at a time? Or will it be provided with all rows of a request_id at once, and asked to predict the score for each row?
4. I want to understand the rules for a row-level model baseline. Is it fine to use the single row feature values as inputs to the model, even if they include an aggregate feature from the same row?
Thanks!

[Comment] Avishek Pal (@avishekpal, organizer):
Hi @sumanjalisegu,
1. Features given as part of the row, including precomputed aggregates from user or video history, are allowed.
2. We can't know for sure which columns are aggregates, but a simple rule to follow is: you can use any feature in the row — no need to overthink it.
3. At serving time, the model sees one row at a time.
4. Yes, it's fine to use single row feature values as inputs, even if they include an aggregate feature from the same row.
Hope this helps!
