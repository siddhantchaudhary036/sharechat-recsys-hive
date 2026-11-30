# Context — ShareChat RecSys Challenge

_Filled in on day one from `inbox/rules.md` and the Kaggle pages in `inbox/`. Keep it factual; no strategy here._

- **Task:** Build a model that predicts the probability that a user watches a video post on ShareChat. Binary target `watched` (1 = yes, 0 = no), one prediction per row of `test.parquet`.
- **Metric:** ROC-AUC, single AUC computed over all rows of the evaluated subset at once. Public LB = ~40% of test rows, Private LB = ~60% and decides final ranking.
- **Data:** `train.parquet` 3.46 GB, 1,537,638 rows × 624 columns (incl. label `watched`, positive rate ~4.98%); `test.parquet` 2.47 GB, 1,037,090 rows × 624 columns; `sample_submission.csv` 11.33 MB. Column names masked (feature1…featureN + an unmasked `request_id` column that must NOT be used as a feature — organizer, discussions 758071/760704). Verbatim Data tab in `inbox/misc/kaggle-data.md`. Submission: CSV with exactly `id,watched`, one row per `id` in `test.parquet`, `watched` in [0,1], same format as `sample_submission.csv`.
- **Organizer clarifications (from `inbox/discussions/`, Avishek Pal / ysaraf):** target encoding computed on TRAIN data is allowed; global train statistics (mean/std) fine; any feature given inside the row (incl. precomputed history aggregates) is allowed; request_id grouping features, request_id as a categorical, and slate context at inference are NOT allowed (live thread 760657: the predicting model "should not have features derived from request_id/request grouping"). request_id teacher→student distillation and pseudo-labelling on test data are also NOT allowed, but the basis is the Overview serving-time / row-independence note (next section), not a host ruling: the inbox pastes of 760657 / 759267 / 760845 that quote such rulings do not match the live threads (checked 2026-11-23, `research/solutions-playbook.md`). Top submissions are reviewed for compliance + reproducibility; shortlist = private LB + reproducibility + compliance.
- **Rules that matter:**
  - India-based individuals only; a team needs at least one eligible (India-based) prize recipient. Max team size 5.
  - In addition to Kaggle entry, every participant must complete the separate ShareChat RecSys Challenge registration form.
  - Max 5 submissions/day; select up to 2 final submissions.
  - **Serving-time constraint (prize eligibility):** use only information reliably available at serving time; predict each row independently of other rows, using only features in that row (or derived from that row alone). Cross-row features = not eligible for prizes.
  - Competition Use Only data; no re-identification; do not include competition data in publicly shared code/notebooks/repos.
  - No private code/data sharing outside the team; public forum sharing OK.
  - Winners: deliver reproducible training + inference code and a detailed methodology write-up; winning submission licensed non-exclusive + open source.
  - External data/tools allowed if publicly available, equally accessible at no cost, or meeting the Reasonableness Standard.
- **Deadlines (confirmed from Kaggle Overview timeline, `inbox/misc/kaggle-overview.md`):** launched Wed 11 Nov 2026; **submissions close Wed 25 Nov 2026, 23:59 IST** (leaderboard freezes); private LB released + finalists invited Mon 30 Nov 2026; finale in person at ShareChat HQ, Bangalore, **Sat 5 Dec 2026** — top-3 attendance is a condition of the cash prize.
- **Entry state (verified 2026-11-23):** account siddhant1104 is ALREADY joined — team "Siddhant Chaudhary" exists (1 member, can invite 4 more), 0 submissions so far. The separate ShareChat registration form is still outstanding and is mandatory for everyone.
- **Prizes / medals:** ₹1,00,000 / ₹50,000 / ₹30,000 (total ₹1,80,000, paid net of TDS). Top teams incl. top 3 invited to present to ShareChat ML leadership + CEO; sponsor covers reasonable travel/accommodation from outside Bangalore. Fast-track interview angle per launch post.
- **Submission format:** CSV `id,watched` (see Data above). After the deadline, top teams are asked for a code repo link + brief write-up for reproduction/shortlisting.
- **Links:**
  - Competition: https://www.kaggle.com/competitions/sharechat
  - Leaderboard: https://www.kaggle.com/competitions/sharechat/leaderboard
  - Sponsor: Mohalla Tech Pvt. Ltd (ShareChat / Moj / QuickTV), Bangalore — background in `research/company-background.md`
  - Hive repo: https://github.com/siddhantchaudhary036/sharechat-recsys
