# Drop tabr2, ship N1, stop tuning TabR

TabR is at its ceiling as a leg, and under equal weights it slightly lowers the score. Removing tabr2 from the 19-model public-best mean gains **+0.000032 on V2, positive in 7 of 8 time blocks**. Adding any of the other saved TabR arms loses **0.000016-0.000045**, positive in 0-2 of 8 blocks ([eqmean_check.json](../results/eqmean_check.json)). At its measured correlation (logit corr 0.980-0.986 with xgb, nn and tf), a TabR NN needs about **+0.001 solo AUC** (0.8393 → ~0.8405) before it adds anything to an equal mean. The best-evidenced untried levers are more seeds, Muon and XGB→TabR distillation. Extrapolated from HomeCredit-style benchmarks, their centre estimates are about +0.0003-0.0005 solo (distillation's range is wider, 0 to +0.002), and each needs a V2 screen plus a full fit: 2-3 hours on the serialized GPU, with the result most likely inside noise. The only retrieval output that helps the equal mean is **N1**: the sid XGB plus label-free neighbour aggregates. It adds +0.000027 as one extra leg, and **"sub19 − tabr2 + N1" gains +0.000058 on V2 / +0.000044 on h2**. The N1 full fit is deployed and needs only your OK (~$0.5, under an hour on one L4). Every one of these effects is below the ±0.0001 single-run noise. On the 25 Nov submissions, V2 and the public LB put three compositions in different orders at this scale. So the case rests on a consistent sign across time blocks, on ensemble theory, and on benchmark evidence that retrieval suffers most under time shift. Recommendation: approve the N1 full fit, offer sub19 − tabr2 + N1 as the TabR-path candidate, never ship the merge-2 `tabr` leg, and close TabR GPU work.

## Equal weights make every TabR NN a −0.00003 drag

About **55 retrieval runs and ~$10-11 of GPU** lifted TabR solo V2 from 0.83695 (merge-2) to 0.83932 (tabr2) and 0.83959 (C23). That is still **0.0014-0.0017 below xgb's 0.84100**, and no TabR NN arm ever earned Caruana weight in the full pool ([inventory](<../research_notes/TabR score improvement routes/inventory_and_eqmean.md>)). The defect fixes raised solo AUC by 0.0024 and correlation with it: logit corr with nn went from 0.9715 to 0.9816, and the H2 blend gate came in at −0.00001 ([LOG 25 Nov 00:40](../../../LOG.md)). TabR's disagreement with the blend has **correlation −0.0012 with the blend's residual**. In other words it is noise ([DREAM_PASS §3](../DREAM_PASS.md)).

The fresh CPU measurement in the 19-model public-best composition (V2 0.841745) shows the same picture under the weighting we actually ship:

| Change to the public-best equal mean (sub19) | Δ all V2 | Δ h2 | blocks > 0 |
|---|---|---|---|
| remove tabr2 | +0.000032 | +0.000022 | 7/8 |
| add tabr2 a second time | −0.000038 | −0.000031 | 0/8 |
| add B2 / B3 / B4 / C23 | −0.000026 .. −0.000045 | −0.000023 .. −0.000035 | 0-1/8 |
| swap C23 in for tabr2 | +0.000010 | +0.000005 | 6/8 |
| add N1 | +0.000027 | +0.000024 | 7/8 |
| swap N1 in for xgb | +0.000016 | +0.000019 | 5/8 |
| **remove tabr2, add N1** | **+0.000058** | **+0.000044** | n/a |

In the 22-leg legs.json pool, the merge-2 `tabr` leg (0.83695) is the most harmful. Removing it gains +0.000058 (7/8 blocks), and removing both TabR legs gains +0.000082 (8/8) ([eqmean_check.json](../results/eqmean_check.json)).

Theory predicts this sign. Under a binormal model, adding a member at equal weight helps only if its optimal weight is above about half of 1/(M+1), roughly 0.024 at M=20. For a member at 0.8395 among 20 legs with pairwise correlation 0.985, the break-even within-class correlation is **about 0.982**. At 0.97 the gain is +0.00013; at 0.99 it is −0.00009 ([equal-weight note](<../research_notes/TabR score improvement routes/equal_weight_ensembling.md>)). This is a derivation, not a published result, and our logits are not binormal. Still, tabr2's correlations of 0.980-0.986 sit on the break-even point, its Caruana weight was 0-0.02, and the measured add of a second tabr2 copy is −0.000038.

The same model gives an exchange rate: **0.005 lower correlation is worth about 0.001 solo AUC**. The measured rate is worse. C23's +0.00027 solo turned into +0.000010 in the mean, about 0.04 of mean-gain per unit of solo gain. Every attempt to decorrelate TabR paid far more solo AUC than it bought back. The B1 residual arm got correlation down to 0.982 but lost 0.0036 solo ([LOG 25 Nov 10:15](../../../LOG.md)).

## No untried TabR lever clears +0.001 solo in seven hours

The ceiling is structural, not a tuning gap. The hive measured, forward in time over XGB, every way a retrieval head can beat a row-wise model: entity memory (item/author target encoding) came in at **−0.00007**, local structure (kNN of the blend's residuals) at **−0.00003 .. −0.00128**, and non-stationarity (trend and momentum) at **−0.00014**. With 5% positives, k=50 holds **about 2.5 positives**, so the label channel is mostly noise and attention goes near-uniform ([DREAM_PASS §10](../DREAM_PASS.md)). The benchmarks agree. On TabReD's time splits, TabR moves from +1.34% over MLP on random splits to **−2.78% under MLP**. On HomeCredit, the closest public analogue to our data, XGBoost scores 0.8670 vs TabR 0.8501 ([TabReD](https://arxiv.org/abs/2406.19380)). Our gap of 0.0017 is already about 10x smaller than that norm.

| Untried lever | Best external evidence (time-split / CTR-like) | TabR solo (est.) | Equal-mean effect (est.) | GPU work | Verdict |
|---|---|---|---|---|---|
| Seeds 2 → 5 | HomeCredit TabR 0.8501 → 0.8548 with 5 seeds ([TabM T20](https://arxiv.org/abs/2410.24210)); ours: 2-seed bag +0.00058 over the seed mean | +0.0003-0.0004 | add stays about −0.00002 | 3 V2 + 3 test seeds, ~$3 | No |
| Muon on the hidden matrices | HomeCredit +0.0034 / +0.0036 on 2 of 5 variants, −0.0007 / −0.0004 on 2 others; W/T/L 55/25/5 ([2604.15297](https://arxiv.org/html/2604.15297v2)) | −0.0005 .. +0.0035, centre +0.0005 | about 0 at the centre | 3-4 LR runs + full fit, ~$3-4 | No |
| XGB → TabR distillation (train-row OOF soft labels) | Amex: NN 0.798 vs LGBM 0.799; 50/50 blend +0.001 CV / +0.002 LB ([local note](../../../research/sources/05-anon-tabular/amex-default-prediction/writeups/14-deotte-transformer-distillation.md)) | 0 .. +0.002 | raises corr with XGB; likely about 0 | XGB OOF + V2 + full, ~$2-3 | No (time; legality ask) |
| k 96/200 + learned temperature | TabR default m=96; LoCalPFN 0.916 → 0.934 going 20 → 1000 neighbours, ≤130k rows ([LoCalPFN](https://arxiv.org/html/2406.05207)) | about 0 | about 0 | V2 + full, ~$2 | No: larger k ≈ TE, measured −0.00007 |
| Class-split likelihood-ratio retrieval (N2) | none on tabular AUC | unknown | unknown | V2 + full, ~$1.6 | No: label channels ≤ 0 |
| Time modulation / short EMA / feature scaling / AUC-M head | TabM HomeCredit 0.8290 → 0.8457 but static vs modulated p = 0.063 ([2512.03678](https://arxiv.org/html/2512.03678v1)); CTR pairwise +0.0007 only at 3.3% CTR ([2403.14144](https://arxiv.org/html/2403.14144v2)) | ≤ +0.0005 | ≤ +0.00002 | 1-2 runs each | No |
| TabPFN-3 / TabICLv2 leg | validated to 1M × 200; no CTR or TabReD numbers; licence bars commercial use of outputs ([TabPFN-3](https://arxiv.org/html/2605.13986)) | unknown | unknown | new path, about 2 H100-h | No |
| Fresher test-time bank | TabR online updates; Cai & Ye lag reduction ([Cai & Ye](https://arxiv.org/html/2502.20260)) | n/a | n/a | 0 | Already done: the tabr2 full fit banks all train rows |

The "est." columns are extrapolations. The equal-mean column applies the measured C23 conversion rate to the solo estimate. Even the best-case lever, Muon at +0.0035 on HomeCredit, takes two serialized GPU jobs to measure and a third to ship, and its centre estimate lands inside noise.

Distillation is the one lever with a real mechanism for reaching XGB-level solo AUC, but the theory cuts against it under equal weights: a student that imitates XGB becomes a weaker copy of a leg the mean already holds. On legality, distilling train-row OOF teacher predictions is **not** the banned request_id teacher→student distillation. CONTEXT.md bans only the request_id form ([CONTEXT.md](../../../CONTEXT.md)), and the hive's legality note says distillation "is only banned for request_id" ([retrieval-legality.md](../../../research/retrieval-legality.md)). **Please confirm this reading before anyone builds it.** There is also a train/serve skew: random OOF folds give early rows soft labels from models that saw later rows. That is legal (train rows only), but it is skew.

## N1 is the only retrieval output worth shipping

N1 moves retrieval out of the leg and into the strongest leg's inputs. It adds 124 columns to the sid XGB recipe: means of the top-30 gain features over each row's k=10/100 nearest train rows, in user-embedding and video-embedding PCA-32 cosine spaces. No labels are used, and bank rows within ±4 h of the query are excluded. Its V2 solo is **0.84073 (−0.00027 vs xgb)**. In the blend it got Caruana pool weight 0.19 (+0.000067) and +0.000035 in the 22-leg equal mean ([LOG 25 Nov 12:20](../../../LOG.md)).

The numbers split its value into two parts. The swap for xgb (+0.000016) is the information gain. The extra ~+0.000011 from adding N1 rather than swapping comes from giving the sid-XGB family 2 of 20 slots, where Caruana had wanted xgb at 0.14 vs the 1/19 = 0.053 that equal weights give it. That second part is an inference from the table, not a separate measurement. The fixes tried later raised solo AUC but lowered blend gain: gate_prune reached 0.84097 solo but only +0.000025 in the equal mean. The original arm stays the pick ([LOG 25 Nov 15:20](../../../LOG.md)).

The full fit is ready ([n1_modal.py](../n1_modal.py)). The app `tabr-n1` was deployed at 15:40 with `run_full` ([deploy_n1.log](../logs/deploy_n1.log)). It uses all train rows as the bank with the same ±4 h timestamp rule (no request_id), and searches test rows in float64. A row-independence assert recomputes 512 test rows in reverse order with a different chunk size and requires max diff < 1e-4. It then trains **2 seeds × 500 rounds** (V2 best iterations were 380/480 on 1.15M rows), saves both boosters, and writes a 1,037,090-row CSV. Cost is about $0.5 ([DREAM_PASS §9](../DREAM_PASS.md)). Launch is `python work/tabr/n1_modal.py full`, which spawns detached.

The real risk is horizon. N1's solo deficit grows from **−0.00004 at 0-2 h to −0.00042 at 9-14 h** after the fit end ([DREAM_PASS §8](../DREAM_PASS.md)). Test runs 0-78 h past train, with a median of about 40 h ([gap note](../../../scratch/kaggle-post-cv-public-gap.md)). The blend gain on the 9-14 h rows held at +0.000030, but nothing beyond 14 h can be measured on V2. The hive's 48-60 h proxy has a seed spread of 0.0016, about 50x N1's effect, so it cannot settle the question ([LOG 25 Nov 15:15](../../../LOG.md)). Both the xgb and N1 V2 preds also early-stop on V2, which makes them mildly optimistic. Expect a small positive on test, with a real chance of zero.

The other N1 follow-ups follow the same pattern as the fixes and do not fit before the deadline. N1b, with lag-matched neighbours (~$0.3 plus a full fit), makes N1 more XGB-like. Feeding the N1 columns into an NN leg has a close precedent: RealMLP with 39 ID encodings got only +0.00003 in the blend ([LOG 25 Nov 03:08](../../../LOG.md)). On legality, N1 reads other train rows at serving time, the same small risk under a strict reading that retrieval-legality.md describes for TabR. It is the same class of lookup as the train-computed target encoding the organizers allowed.

## Change one slot in the composition, not the combiner

Under equal weights, **the number of members each family gets is its weight**, so the composition moves follow directly from the first table. Ship sub19 − tabr2 + N1 (+0.000058 / +0.000044). Never ship the merge-2 `tabr` leg, even though its test CSV exists. Do not add TabR seeds or arms as separate members, since every measured add is negative. Do not pay ~$1 for a C23 full fit to gain +0.000010.

Steelman for keeping tabr2: it is in the public-best submission, and it wins on authors unseen in the fit window (5% of V2 rows, 0.8069 vs nn 0.8056) ([DREAM_PASS §3](../DREAM_PASS.md)). The longer test horizon probably raises that share. But a 10% tabr2 mix gained only +0.00018 *inside* that segment, which is order 1e-5 overall even at triple the share. TabReD also names retrieval as the family hurt most by time shift.

Switching the combiner is a separate decision, and it belongs to you. At 5% prevalence a probability mean behaves like an odds mean, so each member's logit scale acts as a hidden weight. A logit mean or a frozen per-member quantile→probit map would equalise scale ([equal-weight note](<../research_notes/TabR score improvement routes/equal_weight_ensembling.md>)). The check is free on CPU but unmeasured, and choosing between combiners on V2 is a blend-wide selection. Per-member Platt slopes scale with each member's discrimination, which makes them weight-fitting under another name. Treat them as covered by the ban. Benchmarks back the ban itself: unconstrained weight optimisation overfits ROC-AUC ([Purucker & Beel](https://arxiv.org/abs/2307.00286v1)).

Do not expect the public LB to referee any of this. On 25 Nov, V2 ranked Arsen-only (0.84177) > half/half (0.84176) > all-19 (0.84174). Public ranked all-19 (0.83529) > Arsen-only (0.83526) > half/half (0.83525). Earlier, a +0.0004 V2 Caruana gain (0.84184 vs 0.84144) came out −0.00004 on public ([LOG 25 Nov 04:45](../../../LOG.md)).

## Seven hours buy one GPU job and one CSV

| Step | Where | Cost | Time |
|---|---|---|---|
| Your OK → launch N1 full fit | Modal modal-acct-b, 1 L4 | ~$0.5 | under 1 h (est.) |
| Verify: assert passed, seed corr, mean pred, test spearman vs xgb | CPU | $0 | ~10 min |
| Build sub19 − tabr2 + N1; recompute +0.000058 with eqmean_check; hash; LOG | CPU | $0 | ~15 min |
| Hand over next to the public-best 1_all_eq as the safe pick | you | n/a | n/a |
| Any further TabR / retrieval GPU | closed | $0 | GPU freed for other paths |

## Conclusion

Equal weighting changes the TabR question. It is no longer "how good can TabR get" but "is it worth one of 20 equal slots". The answer has a numeric bar: about +0.001 solo AUC or about 0.005 lower within-class correlation. No lever in the literature reliably clears that bar for retrieval on time-split data. The same CPU screen (equal-mean add/remove deltas with time-block sign counts, before any GPU) is the cheapest test for any late leg in any path.

Retrieval paid off here only as a feature generator for the strongest leg, not as a learner. The decisive unknown, the test horizon beyond 14 h, is invisible to V2. Of the two recommended moves, dropping tabr2 is the more robust half: it removes the most shift-exposed component. Adding N1 is the speculative half, cheap enough to take. If the competition had another week, the two experiments with real mechanisms would be train-row XGB→TabR distillation, once the legality reading is confirmed, and Muon. Neither fits in seven hours.
