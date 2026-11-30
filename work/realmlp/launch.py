"""Launch RealMLP on Modal modal-acct-c (ONE L4 container; nothing else may run there).
  python work/realmlp/launch.py smoke     100k fit / 50k valid rows, 2 epochs: GPU path + timing (~$0.05)
  python work/realmlp/launch.py full      the single V2 run (all 1.15M fit rows, 8 epochs, best epoch by valid AUC)
Spend log: out/realmlp/spend.json (L4 + 4 cores + 48 GiB list price)."""
import os, sys, json, time, subprocess
os.environ["MODAL_PROFILE"] = "modal-acct-c"; os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["MODAL_IMAGE_BUILDER_VERSION"] = "2025.06"   # newest our client supports (workspace default 2026.10 is too new)
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).parent
SPEND = ROOT / "out/realmlp/spend.json"
RATE = 0.80 + 4 * 0.047 + 48 * 0.008          # $/h, L4 price (T4 fallback is cheaper: 0.59) -> upper bound

RUNS = {"smoke": {"name": "smoke_l4", "smoke": 100_000, "params": {"n_epochs": 2}},
        "full": {"name": "v2_realmlp_td", "seed": 0},
        # full V2 run 1: RealMLP-TD defaults + 4-member ensemble (screen: +0.0009 vs defaults at 300k rows)
        "r1": {"name": "v2_r1_ens4", "seed": 0, "params": {"n_epochs": 8, "n_ens": 4}},
        # full V2 run 2: every run so far peaked at its LAST epoch -> 3x the epochs (the coslog4 lr schedule stretches with
        # it); label smoothing off so logits sit on the other legs' scale (round 1: +0.0003, noise); ens 4.
        "r2": {"name": "v2_r2_ep24", "seed": 0, "params": {"n_epochs": 24, "n_ens": 4, "use_ls": False}},
        # full V2 run 3: run 2's recipe (20 epochs: run 2 peaked at 21 of 24) + 39 out-of-block ID encodings
        # (item/author/f20 counts, smoothed TE of 9 IDs + 9 crosses; fit-window stats only) = information the NN legs lack
        "r3": {"name": "v2_r3_idenc", "seed": 0, "id_enc": True, "params": {"n_epochs": 20, "n_ens": 4, "use_ls": False}}}


# Recipe screen (code-perfecting budget): 300k random fit rows, ALL V2 valid rows, 6 epochs; one change each vs s_A.
SCREEN_FIT = 300_000
_S = dict(n_epochs=6)
SCREEN = [dict(name="s_A", params=dict(_S)),                                   # RealMLP-TD defaults, batch 1024
          dict(name="s_A_seed1", seed=1, params=dict(_S)),                     # seed noise reference
          dict(name="s_nols", params=dict(_S, use_ls=False)),                  # label smoothing off (we score AUC)
          dict(name="s_ens4", params=dict(_S, n_ens=4)),                       # 4-member internal ensemble
          dict(name="s_bs256", params=dict(_S, batch_size=256))]               # the batch size the default lr was tuned at
# Round 2 (after round 1: ens4 +0.0009, nols/bs256 noise): inputs, width, regularisation, embeddings, lr, length.
# Baseline = mean of s_A / s_A_seed1 = 0.83647 (seed spread 0.0004). Single member each (n_ens=1) for speed.
SCREEN2 = [dict(name="s2_top100", keep_top=100, params=dict(_S)),             # Arsen's lever: top-k inputs by XGB gain
           dict(name="s2_top250", keep_top=250, params=dict(_S)),
           dict(name="s2_w512", params=dict(_S, hidden_sizes=[512] * 3)),     # wider
           dict(name="s2_drop0", params=dict(_S, p_drop=0.0)),                # 1.15M rows may need less dropout
           dict(name="s2_drop30", params=dict(_S, p_drop=0.3)),
           dict(name="s2_sig05", params=dict(_S, plr_sigma=0.05)),            # periodic embedding frequency scale
           dict(name="s2_plr32", params=dict(_S, plr_hidden_1=32)),           # bigger numeric embeddings
           dict(name="s2_lr02", params=dict(_S, lr=0.02)),
           dict(name="s2_lr08", params=dict(_S, lr=0.08)),
           dict(name="s2_ep12", params=dict(_S, n_epochs=12)),                # longer (every round-1 run peaked last)
           dict(name="s2_raw", raw_emb=True, params=dict(_S)),                # + the 448 raw embedding dims (TabM c5 sees them)
           dict(name="s2_raw_top250", raw_emb=True, keep_top=250, params=dict(_S))]   # raw dims + top-250 numerics
SCREENS = {"screen": SCREEN, "screen2": SCREEN2}
BASELINE = 0.83647


def log_spend(what, mins):
    sp = json.loads(SPEND.read_text()) if SPEND.exists() else []
    sp.append({"what": what, "minutes": round(mins, 2), "usd": round(mins / 60 * RATE, 3)}); SPEND.write_text(json.dumps(sp, indent=1))
    print(f"{what}: {mins:.1f} min ≈ ${mins / 60 * RATE:.2f} (upper bound); modal-acct-c total ${sum(x['usd'] for x in sp):.2f}")
    return sp


def busy():
    r = subprocess.run(["modal", "container", "list", "--json"], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=os.environ)
    return len(json.loads(r.stdout or "[]"))


def main(which):
    t0 = time.time()
    while busy():                       # 1 GPU job at a time: wait for the previous one (max 30 min)
        if time.time() - t0 > 1800: print("modal-acct-c still has a running container after 30 min, not launching"); sys.exit(1)
        time.sleep(15)
    r = subprocess.run([sys.executable, "-m", "modal", "deploy", "realmlp_modal.py"], cwd=HERE, env=os.environ,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(r.stdout[-300:], r.stderr[-800:]); assert r.returncode == 0
    t = time.time()
    if which in SCREENS:
        SC = SCREENS[which]
        print(f"{time.strftime('%H:%M:%S')} {which} {[c['name'] for c in SC]} on fit {SCREEN_FIT} / valid all", flush=True)
        rs = modal.Function.from_name("realmlp", "screen").spawn(SC, SCREEN_FIT, 0).get(timeout=3 * 3600)
        mins = (time.time() - t) / 60; log_spend(which, mins)
        base = BASELINE
        for r in rs:
            if r.get("status") != "ok": print(r.get("error", "")[-2000:]); continue
            print(f"  {r['name']:8s} auc {r['auc']:.5f}  Δ vs base {r['auc'] - base:+.5f}  best ep {r['fit_params'][0]['stop_epoch']} "
                  f"curve {[round(a, 4) for a in r['val_auc_by_epoch']]}  {r['fit_s'] / 60:.1f} min  {r['gpu']}")
        print(f"call wall {mins:.1f} min")
        return
    cfg = RUNS[which]
    print(f"{time.strftime('%H:%M:%S')} launching {cfg}", flush=True)
    res = modal.Function.from_name("realmlp", "train").spawn(cfg).get(timeout=4 * 3600)
    mins = (time.time() - t) / 60; sp = log_spend(cfg["name"], mins)
    print(json.dumps({k: res.get(k) for k in ("status", "auc", "n_fit", "n_va", "load_s", "fit_s", "s_per_epoch", "fit_params", "model_saved")}, default=str))
    if res.get("status") != "ok": print(res.get("error", "")[-2000:])
    print(f"call wall {mins:.1f} min ≈ ${mins / 60 * RATE:.2f} (upper bound); modal-acct-c total ${sum(x['usd'] for x in sp):.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
