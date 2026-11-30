# Read-only: from W1 v0 per-epoch histories, fit peak-AUC step count vs fit-window size F and extrapolate to FULL (1,537,638 rows).
# Output (2026-11-23): steps ~ F^0.48 -> FULL peak ~1920 steps = 2.56 epochs at batch 2048 (V2 check: predicted 2.98 ep, observed seed-1 best ep 3).
# Cost of missing the peak by one epoch (per seed): 0.00003-0.00101, median ~0.0007.
import json, math, numpy as np
R = "~/Downloads/ML-Competitions/sharechat-recsys/work/nn-pipeline/results/W1"
pts = []
for f, F in [("K1", 600e3), ("V1", 800e3), ("K3", 1e6)]:
    d = json.load(open(f"{R}/v0__{f}.json"))
    for r in d["runs"]:
        a = [h["auc"] for h in r["hist"]]; b = int(np.argmax(a))
        print(f, "seed", r["seed"], "best ep", b + 1, "steps", (b + 1) * r["steps_per_epoch"],
              "drop -1ep %.5f" % (a[b] - a[b - 1]) if b > 0 else "", "drop +1ep %.5f" % (a[b] - a[b + 1]) if b + 1 < len(a) else "")
        pts.append((F, (b + 1) * r["steps_per_epoch"]))
pts.append((1.15e6, 3 * math.ceil(1.15e6 / 2048)))   # V2 seed 1 (log line before the outage): best epoch 3
s, i = np.polyfit(np.log([p[0] for p in pts]), np.log([p[1] for p in pts]), 1)
print("steps ~ F^%.2f" % s)
for F in [1.15e6, 1_537_638]:
    st = math.exp(i + s * math.log(F)); print(int(F), "peak steps %.0f" % st, "epochs %.2f" % (st / math.ceil(F / 2048)))
