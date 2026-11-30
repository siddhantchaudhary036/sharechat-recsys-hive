import json, collections, sys
R=[json.loads(l) for l in open("work/fe_hunt/results/runs.jsonl")]; g=collections.defaultdict(list)
for r in R: g[(r['arm'],tuple(r.get('champ',[])))].append(r)
for k,v in g.items():
    if len(sys.argv)>1 and k[0] not in sys.argv[1:]: continue
    m=lambda f: sum(r[f] for r in v)/len(v)
    print(f"{k[0]:12s} champ={'+'.join(k[1]) or '-':10s} n={len(v)} mean {m('auc'):.5f} h1 {m('h1'):.5f} h2 {m('h2'):.5f} gain {m('new_gain_share'):.3f} seeds {[round(r['auc'],5) for r in v]}")
