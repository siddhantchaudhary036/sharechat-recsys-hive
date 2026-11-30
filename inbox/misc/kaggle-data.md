# Kaggle Data tab — verbatim paste

_Source: https://www.kaggle.com/competitions/sharechat/data — collected 2026-11-23 02:37–02:50 IST. Raw paste, unedited (bracketed notes are the collector's)._

Dataset Description
This dataset contains anonymised, real user–post interactions from ShareChat. Your task is to predict whether the user watches a video post, using only the features of that interaction itself.
This is a row-independent task. Each row of train.parquet and test.parquet is one user–post interaction. Every feature value in a row comes from that interaction alone: either a property of the user, the post, or the request at the moment that row was served. You can use any model you like, including deep learning or embedding-based models.
Important: do not use features that depend on other rows, e.g. aggregates over the same user, post or request in the dataset. In particular, do not use feature columns that are actually aggregates of other rows or that leak the target, and do not use a row's prediction to influence another row's prediction. Solutions using such cross-row information are not eligible for prizes, as explained in the Competition Rules.

Files
• train.parquet (3.46 GB) – the training set. Historical user–post interactions, including the "watched" label you're predicting. It contains the same columns as test.parquet, plus the watched label.
• test.parquet (2.47 GB) – the evaluation set. The same kind of user–post pairs, without the label. Each row has an id, and you submit one prediction per row.
Both files are in Apache Parquet format. They can be read with pandas.read_parquet, Polars, PyArrow, DuckDB or Spark. The files are large, so if memory is tight, consider reading only a sample, or use a memory-mapped parquet reader.

What you're predicting
For every row in test.parquet, predict the probability (between 0 and 1) that the user watches the post.

Submission format
Submit a CSV file with exactly two columns and one row for every id in test.parquet:
• id – the row ID from test.parquet
• watched – your model's predicted probability that the user watches the post
id,watched
1,0.82
2,0.07
3,0.45
Part of the evaluation set is scored for the public leaderboard during the competition. The rest is used for the private leaderboard after the deadline.

Columns
Column names are masked, so they aren't listed here. Load the files to see the full set of columns.
train.parquet is labelled. The label is watched.
[The page states this explicitly; there is NO further column description on the Data tab. Train/test previews in Data Explorer show "Unable to show preview — We don't have metadata for this file".]

Data use
This data is provided only for use in the ShareChat RecSys Challenge. Please don't redistribute it or use it for any other purpose.

Files: 3 files
Size: 5.94 GB
Type: parquet, csv
License: Subject to Competition Rules
Usability: 5.9
Views: 3,109
Downloads: 1,116
Dataset Details: ShareChat RecSys Challenge, Nov 11, 2026, CC BY-NC 4.0
Data Explorer: 5.94 GB — sample_submission.csv / test.parquet (2.47 GB) / train.parquet (3.46 GB)

sample_submission.csv — the only file with a preview / column listing on the page:
- 2 columns:
  • id — Integer, Unique, Range 0 to 1,037,089, No Nulls, 1,037,090 values, "The row ID from test.parquet." Example: "0 1 2 3 4"
  • watched — Float, Range 0.5 to 0.5, Mean 0.5, Std Dev 0, No Nulls, 1,037,090 values, "Your model's predicted probability that the user watches the post." Example: "0.5 0.5 0.5 0.5 0.5"
- Full file list: train.parquet — 3.46 GB; test.parquet — 2.47 GB; sample_submission.csv — 11.33 MB. Total: 5.94 GB, 3 files.
- Row counts (from the Avik Das notebook, which read the parquet metadata — not stated on the Data tab itself): train 1,537,638 rows × 624 columns; test 1,037,090 rows × 624 columns.
