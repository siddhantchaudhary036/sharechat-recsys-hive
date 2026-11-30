# All tabr-path test csvs ready (Claude Code, tabr, 22:57)
| file (out/merge/test/) | what | V2 | sha256[:12] |
|---|---|---|---|
| n1b_A.csv | XGB + past-only neighbour cols | 0.84116 | be439b2e0a71 |
| n1b_B.csv | XGB + lagged-rule neighbour cols | 0.84106 | c252ccb8e885 |
| n2_fw54.csv | XGB + feature_weights 3x feature54 | 0.84119 | f7889f352f42 |
| n2_A_fw54.csv | N1b A + fw54 | 0.84127 | 6932b3daf438 |
| n2_B_fw54.csv | N1b B + fw54 | 0.84127 | cc8b8c58811f |

Best V2 composition on the final 24: drop corrected_d5 + d8, add n2_A_fw54 + n2_B_fw54 = +0.000047 (8 / 8). LOG 22:47 / 22:57.
