# Kaggle Overview tab — verbatim paste

_Source: https://www.kaggle.com/competitions/sharechat — collected 2026-11-23 02:37–02:50 IST. Raw paste, unedited._

ShareChat · Community Prediction Competition · 3 days to go
ShareChat RecSys Challenge
Build a model that predicts the probability that a user watches a video post on ShareChat
Overview / Data / Code / Models / Discussion / Leaderboard / Rules / Team / Submissions

Overview
Rank posts for ShareChat users using anonymised interaction data. Any model is allowed, and scores are based on ranking quality on a hidden test set.
Start — 11 days ago
Close — 3 days to go

Description
Every day, millions of people open ShareChat to see posts in their own language. Showing each person the right content at the right moment is one of the hardest problems we work on.
In this competition, you'll get an anonymised dataset of real user–post interactions. Your job is to build a model that predicts the probability that a user watches a video post on ShareChat.
You can use any approach you like: classic collaborative filtering, gradient-boosted trees, deep learning, or something new. Submissions are scored on a hidden test set with a standard ranking metric, and results appear on a public leaderboard.

How it works
Stage 1: Online submission. Build your model during the two-week build window and submit predictions on the test set. Each submission is scored automatically and ranked on the leaderboard. Alongside your final predictions, please share:
A link to your code repository (for reproducibility)
A brief write-up of your approach
Stage 2: In-office finale. A select group of top participants will be invited to ShareChat HQ in Bangalore to present their approach to our ML leadership and CEO. The top 3 teams on the private leaderboard are always invited. The day includes talks from our ML team on ranking and recommendations at ShareChat, finalist presentations and the winners announcement.

Timeline
Wednesday 11 November 2026 – Competition launches; submissions open
Wednesday 25 November 2026, 23:59 IST – Submission deadline (leaderboard freezes)
Monday 30 November 2026 – Private leaderboard released; finalists invited to the in-office finale
Saturday 5 December 2026 – In-office finale at ShareChat HQ, Bangalore, and winners announced

Eligibility and teams
Open to ML practitioners at all levels.
Open to participants based anywhere in India.
All participants must sign up via our registration form.
Invited finalists present in person at ShareChat HQ, Bangalore. To receive a cash prize, a top 3 team must attend the finale; if it can't, the prize and invitation pass to the next team on the leaderboard.
ShareChat covers travel and accommodation for invited finalists travelling from outside Bangalore.
Teams can have up to 5 members.
Registration is required. Kaggle doesn't share participant contact details with hosts, so every participant must also sign up here: ShareChat RecSys Challenge registration form
We're always looking for people who love these problems, so strong participants are welcome to connect with us about future roles at ShareChat.

Evaluation
Submissions are scored on the eval set with the area under the ROC curve (ROC-AUC) between your predicted scores and the observed target watched (1 = yes, 0 = no).
What the metric measures
ROC-AUC is the probability that a randomly chosen row with watched = 1 receives a higher predicted score than a randomly chosen row with watched = 0. A score of 1.0 is a perfect ranking and 0.5 is no better than random. A single AUC is computed over all rows of the evaluated subset at once.
Public and private leaderboard
The test file contains the rows for both leaderboards, and you do not know which row belongs to which. About 40% of the rows are scored for the public leaderboard, which is updated every time you submit. The remaining 60% are scored for the private leaderboard, which is revealed when the competition ends and decides the final ranking.
Submission File
For every row in test.parquet, predict the probability that the user watches the video. Submit a CSV file, in the same format as sample_submission.csv, with exactly two columns:
id – the row ID from test.parquet
watched – your model's predicted probability that the user watches the video (a value between 0 and 1)
The file must contain one row for every id in test.parquet, plus a header row. For example:
id,watched
1,0.82
2,0.07
3,0.45
After the deadline, the top teams will also be asked for a link to their code repository and a brief write-up of their approach, which the ML team will use to reproduce results and confirm the shortlist.
Important Note: The goal is a model that can serve real requests, so solutions must use only information reliably available at serving time. In particular, the model must predict each row independently of the other rows, using only the features in that row (or features derived from that row alone). Solutions that use features needing information from other rows are not eligible for prizes.

Prizes
A select group of top participants will be invited to ShareChat HQ, Bangalore, to present their approach to our ML leadership and CEO, after which the winners will be announced. 1st, 2nd and 3rd place are decided by the Private Leaderboard ranking, and the top 3 teams must attend the finale in person to receive their cash prize. ShareChat covers travel and accommodation for invited finalists travelling from outside Bangalore.
Total Prizes Available: ₹1,80,000
1st Place - ₹1,00,000
2nd Place - ₹50,000
3rd Place - ₹30,000
All invited finalists also receive:
Swag
The chance to present their approach in person to ShareChat's ML leadership and CEO & Co-founder
Network directly with our ML leadership and CEO & Co-founder
Fast-track to interviews, skipping the application and CV screening stages

Citation
Anil Kumar, Avishek Pal, Saira Mohammed, Sandip Mohanty, and Yatharth Saraf. ShareChat RecSys Challenge. https://www.kaggle.com/competitions/sharechat, 2026. Kaggle.

Competition Host: ShareChat
Prizes & Awards: $2,000 — Does not award Points or Medals
Participation: 202 Entrants / 104 Participants / 97 Teams / 980 Submissions
Tags: Roc Auc Score
