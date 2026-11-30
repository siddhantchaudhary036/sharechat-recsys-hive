"""Greedy step: learned bilinear block (research report #2) vs the XGB champion. Modal modal-acct-b, one job at a time.
  python sid/bilin.py build            CPU (8 CPU/32 GB): bilin + bilin_pairs on K1,V1,K3,V2, one fold at a time
  python sid/bilin.py test [block]     ONE L4: champion + block on 4 folds; keep if mean Δ >= +0.0001 and >= 3/4 folds up
Phase budget $2 (out/sid/bilin_state.json)."""
import os, sys, json, time
os.environ["MODAL_PROFILE"] = "modal-acct-b"; os.environ["MODAL_IMAGE_BUILDER_VERSION"] = "2025.06"   # BEFORE import modal
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, modal
import blend_lab as B, hpo

STATE = B.ROOT / "out/sid/bilin_state.json"; BUDGET = 2.0; RATE_CPU8 = 8 * 0.047 + 32 * 0.008
CHAMP = hpo.XGB                                   # 1771ead8 (greedy champion + emb_pca), 4-fold 0.83998

def load_state(): return json.loads(STATE.read_text()) if STATE.exists() else {"spend": []}
def spent(st): return sum(x["usd"] for x in st["spend"])

def build(blocks):
    """CPU builds, one fold at a time (each spawn().get() waits for the previous). Idle check ONCE at start (our own previous
    container may still be scaling down between folds). Folds where every requested block exists are skipped."""
    st = load_state(); hpo.deploy()
    todo = [f for f in B.FOLDS if any(B.vj(f"feat/{f}/{b}.json") is None for b in blocks)]
    if not todo: print("all folds built:", blocks); return
    if not B.workspace_idle(): sys.exit(1)
    for f in todo:
        t = time.time(); res = modal.Function.from_name("sid-xgb", "build_features_small").spawn(f, blocks).get(timeout=3 * 3600)
        mins = (time.time() - t) / 60; st["spend"].append({"what": f"build {blocks} {f}", "usd": mins / 60 * RATE_CPU8}); STATE.write_text(json.dumps(st, indent=1))
        print(f"{f}: built {res['built']} in {mins:.1f} min; spend ${spent(st):.2f}", flush=True)


def test(blocks):
    """ONE L4 container: champion + each block (one change each) on 4 folds; keep rule per config."""
    st = load_state()
    if spent(st) > BUDGET - 0.3: print(f"BUDGET STOP ${spent(st):.2f}"); return
    hc = B.key(CHAMP); cfgs = {}
    for blk in blocks:
        c = dict(CHAMP); c["blocks"] = list(CHAMP["blocks"]) + [blk]; c["seeds"] = [0, 1]; cfgs[blk] = (B.key(c), c)
    by_fold = {f: [dict(c, name=f"{h}__{f}", wave="CV", scheme=f) for h, c in cfgs.values()] for f in B.FOLDS}
    if not B.workspace_idle(): sys.exit(1)
    print(f"{time.strftime('%H:%M:%S')} ONE L4 container: champion {hc} + {blocks} (one change each) on {B.FOLDS}", flush=True)
    t = time.time(); modal.Function.from_name("sid-xgb", "train_cv").spawn(B.FOLDS, by_fold).get(timeout=8 * 3600)
    mins = (time.time() - t) / 60; usd = mins / 60 * B.RATE_GPU; st["spend"].append({"what": f"test {blocks}", "usd": usd}); STATE.write_text(json.dumps(st, indent=1))
    print(f"container {mins:.1f} min ≈ ${usd:.2f}; phase spend ${spent(st):.2f} / ${BUDGET}")
    report(blocks)


def report(blocks):
    hc = B.key(CHAMP); ref = {f: B.vj(f"results/CV/{hc}__{f}.json")["auc"] for f in B.FOLDS}
    for blk in blocks:
        c = dict(CHAMP); c["blocks"] = list(CHAMP["blocks"]) + [blk]; c["seeds"] = [0, 1]; h = B.key(c)
        new = {f: B.vj(f"results/CV/{h}__{f}.json") for f in B.FOLDS}
        if any(not r or r.get("status") != "ok" for r in new.values()):
            print(blk, "missing/failed", [f for f in B.FOLDS if not new[f] or new[f].get("status") != "ok"]); continue
        d = np.array([new[f]["auc"] - ref[f] for f in B.FOLDS]); keep = d.mean() >= 0.0001 and (d > 0).sum() >= 3
        print(f"{blk:8s} ({h}) mean {np.mean([new[f]['auc'] for f in B.FOLDS]):.5f}  Δ {d.mean():+.5f}  folds {np.round(d, 5).tolist()}  "
              f"up {(d > 0).sum()}/4 -> {'KEEP' if keep else 'reject'}")
        g = new["K3"].get("top_gain", {}); mine = {k: round(v, 4) for k, v in g.items() if k.startswith(("proto", "lin_emb"))}
        print(f"   K3 gain share of its columns (top-50 list): {mine}")


if __name__ == "__main__":
    if sys.argv[1] == "build": build(sys.argv[2].split(","))
    elif sys.argv[1] == "test": test(sys.argv[2].split(","))
    elif sys.argv[1] == "report": report(sys.argv[2].split(","))
