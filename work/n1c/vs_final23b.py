"""Do CA / CB add to FINAL23b (V2 0.841926)? Equal prob mean, V2 preds as in build_final22 (fw54 2-seed, A/B_fw54 3-seed)."""
import numpy as np, json
from sklearn.metrics import roc_auc_score
y = np.load('out/sid/y.npy').astype(np.int8)[1_150_000:]; B8 = np.array_split(np.arange(len(y)), 8)
Z = np.load('out/blendlab/pool_v2.npz', allow_pickle=True); legs = list(Z['legs']); P = Z['P'].astype(np.float64); H = int(Z['H'])
m = lambda pat, ss: np.mean([np.load(pat.format(s=s)).astype(np.float64) for s in ss], 0)
X = {l: P[:, legs.index(l)] for l in legs}
X['fw54'] = m('out/tabr/n2/V2/fw54_s{s}_va.npy', (0, 1))
X['A_fw54'] = m('out/tabr/n2/V2/A_fw54_s{s}_va.npy', (0, 1, 2)); X['B_fw54'] = m('out/tabr/n2/V2/B_fw54_s{s}_va.npy', (0, 1, 2))
X['CA'] = m('out/n1c/V2/CA_s{s}_va.npy', (0, 1)); X['CB'] = m('out/n1c/V2/CB_s{s}_va.npy', (0, 1))
F23b = json.load(open('work/final22/final23b.json'))['legs']
def sc(ls):
    q = np.mean([X[l] for l in ls], 0); return roc_auc_score(y, q), roc_auc_score(y[:H], q[:H]), roc_auc_score(y[H:], q[H:]), [roc_auc_score(y[b], q[b]) for b in B8]
b = sc(F23b); print(f"FINAL23b rebuilt V2 {b[0]:.6f} (record 0.841926)")
sw = lambda a, c: [c if l == a else l for l in F23b]
V = {"+CA +CB": F23b + ['CA', 'CB'], "+CA": F23b + ['CA'], "+CB": F23b + ['CB'],
     "A_fw54->CA, B_fw54->CB": sw('A_fw54', 'CA')[:-0 or None] and [('CA' if l == 'A_fw54' else 'CB' if l == 'B_fw54' else l) for l in F23b],
     "A_fw54->CA": sw('A_fw54', 'CA'), "B_fw54->CB": sw('B_fw54', 'CB'), "n1bA->CA": sw('n1bA', 'CA'), "n1bA->CB": sw('n1bA', 'CB')}
res = {}
for k, ls in V.items():
    s = sc(ls); blk = sum(u > v for u, v in zip(s[3], b[3])); res[k] = dict(dV2=s[0] - b[0], dh1=s[1] - b[1], dh2=s[2] - b[2], blocks=blk)
    print(f"{k:24s} dV2 {s[0] - b[0]:+.6f} dh1 {s[1] - b[1]:+.6f} dh2 {s[2] - b[2]:+.6f} {blk}/8")
lg = lambda p: np.log(p / (1 - p))
print("logit corr CA~A_fw54 %.4f  CB~B_fw54 %.4f  CA~CB %.4f" % (np.corrcoef(lg(X['CA']), lg(X['A_fw54']))[0, 1], np.corrcoef(lg(X['CB']), lg(X['B_fw54']))[0, 1], np.corrcoef(lg(X['CA']), lg(X['CB']))[0, 1]))
print("solo A_fw54 %.5f B_fw54 %.5f CA %.5f CB %.5f" % tuple(roc_auc_score(y, X[k]) for k in ('A_fw54', 'B_fw54', 'CA', 'CB')))
json.dump(res, open('work/n1c/vs_final23b.json', 'w'), indent=1)
