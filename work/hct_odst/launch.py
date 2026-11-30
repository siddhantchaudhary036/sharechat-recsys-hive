"""HCT-NN port on V2, Modal modal-acct-c (ONE GPU job; waits while any container runs in the workspace).
  python launch.py spec     build out/hct_odst/spec_v2.npz from the local V2 matrix (CPU, ~35 s)
  python launch.py upload   copy the spec to realmlp-sharechat /hct/spec_v2.npz
  python launch.py run      arms A_verbatim then B_bce on the full V2 fold -> out/hct_odst/<arm>/ (preds, result, model)
Spend is appended to out/realmlp/spend.json (one tally for the modal-acct-c workspace)."""
import os, sys, json, time, subprocess
os.environ["MODAL_PROFILE"] = "modal-acct-c"; os.environ["PYTHONIOENCODING"] = "utf-8"; os.environ["MSYS_NO_PATHCONV"] = "1"
os.environ["MODAL_IMAGE_BUILDER_VERSION"] = "2025.06"
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).parent; OUT = ROOT / "out/hct_odst"
ARMS = ["A_verbatim", "B_bce"]
RATE = 0.80 + 4 * 0.047 + 48 * 0.008          # L4 + 4 CPU + 48 GB, $/h (A10G is ~$1.10)


def sh(*a, timeout=600):
    try:
        r = subprocess.run(list(a), capture_output=True, text=True, encoding="utf-8", errors="replace", env=os.environ, timeout=timeout)
        print((r.stdout + r.stderr)[-500:]); return r
    except subprocess.TimeoutExpired:
        print("timeout:", a); return None


def busy():
    r = subprocess.run(["modal", "container", "list", "--json"], capture_output=True, text=True, encoding="utf-8", env=os.environ)
    return len(json.loads(r.stdout or "[]"))


def spec():
    sys.path.insert(0, str(HERE)); import hct_core
    OUT.mkdir(parents=True, exist_ok=True); hct_core.build_spec(str(ROOT / "out/realmlp"), str(OUT / "spec_v2.npz"))


def upload():
    sh("modal", "volume", "put", "--force", "realmlp-sharechat", str(OUT / "spec_v2.npz"), "/hct/spec_v2.npz")
    sh("modal", "volume", "ls", "realmlp-sharechat", "/hct"); sh("modal", "volume", "ls", "realmlp-sharechat", "/v2")


def run():
    t0 = time.time()
    while busy():
        if time.time() - t0 > 3600: print("modal-acct-c busy for 60 min, not launching"); sys.exit(1)
        time.sleep(20)
    r = subprocess.run([sys.executable, "-m", "modal", "deploy", "hct_modal.py"], cwd=HERE, env=os.environ,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(r.stdout[-200:], r.stderr[-600:]); assert r.returncode == 0
    t = time.time(); print(time.strftime("%H:%M:%S"), "run", ARMS, flush=True)
    res = __import__("modal").Function.from_name("hct-odst", "run").spawn(ARMS).get(timeout=3 * 3600)
    mins = (time.time() - t) / 60
    sp_path = ROOT / "out/realmlp/spend.json"; sp = json.loads(sp_path.read_text()) if sp_path.exists() else []
    sp.append({"what": "hct_odst " + "+".join(ARMS), "minutes": round(mins, 2), "usd": round(mins / 60 * RATE, 3)})
    sp_path.write_text(json.dumps(sp, indent=1))
    for r_ in res:
        print({k: v for k, v in r_.items() if k not in ("hist", "hp", "sched", "card")})
    print(f"call {mins:.1f} min ≈ ${mins / 60 * RATE:.2f}")
    for a in ARMS:
        d = OUT / a; d.mkdir(parents=True, exist_ok=True)
        for f in ["result.json", "va_pred.npy", "va_raw.npy", "model.pt"]:
            for _ in range(3):
                r_ = sh("modal", "volume", "get", "--force", "realmlp-sharechat", f"/hct/{a}/{f}", str(d / f), timeout=300)
                if (d / f).exists(): break


if __name__ == "__main__":
    {"spec": spec, "upload": upload, "run": run}[sys.argv[1]]()
