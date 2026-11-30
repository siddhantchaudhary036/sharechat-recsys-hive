"""Stage N1b V2 inputs onto krishna's own sid-sharechat volume (bruno has no credit; jobs cannot read across workspaces).

Robust version of stage_krishna.sh (the CLI `modal volume get` hung near the end of a 287 MiB file): every transfer is a
child process with a timeout + 3 retries, sizes are checked in BYTES via the SDK on both ends, finished files are skipped.
Train-side cache comes from the identical local copies in out/sid (byte sizes verified against bruno); the rest from bruno.
Prints 'STAGED' at the end (the launch chain waits for it). Usage: python work/tabr/stage_krishna.py
"""
import os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; ST = ROOT / "out/tabr/krishna_stage"
FROM_BRUNO = ["results/CV/1771ead8__V2.json",
              *[f"feat/V2/{b}{s}" for b in ("emb_cross", "latent", "emb_pca") for s in (".json", "_tr.npy")],
              *[f"tabr2/n1/V2/{f}" for f in ("prune_s0.ubj", "prune_s1.ubj", "prune.json", "prune_va.npy")]]
# cache/*: NOT uploaded - krishna's own tf-sharechat volume already holds a byte-identical cache (verified 17:45:
# meta values equal, y / tr_tms sha equal, all sizes equal); n1b_modal mounts it read-only at /tf.
FROM_LOCAL = {}
CHILD = r'''
import os, sys, modal
mode, rpath, lpath = sys.argv[1:4]
vol = modal.Volume.from_name("sid-sharechat", create_if_missing=(mode != "get"))
if mode == "size":
    try:
        e = [x for x in vol.listdir(os.path.dirname(rpath)) if x.path.strip("/") == rpath]
    except Exception:
        e = []
    print(e[0].size if e else -1)
elif mode == "get":
    tmp = lpath + ".part"
    with open(tmp, "wb") as f:
        for chunk in vol.read_file(rpath): f.write(chunk)
    os.replace(tmp, lpath)
elif mode == "put":
    with vol.batch_upload(force=True) as b: b.put_file(lpath, "/" + rpath)
'''


def run(profile, mode, rpath, lpath="", timeout=600):
    env = {**os.environ, "MODAL_PROFILE": profile, "PYTHONIOENCODING": "utf-8"}
    for attempt in range(1, 4):
        try:
            r = subprocess.run([sys.executable, "-c", CHILD, mode, rpath, str(lpath)], env=env, capture_output=True, text=True, timeout=timeout)
            if r.returncode == 0:
                return r.stdout.strip()
            print(f"  {mode} {rpath} attempt {attempt} failed: {r.stderr.strip()[-300:]}", flush=True)
        except subprocess.TimeoutExpired:
            print(f"  {mode} {rpath} attempt {attempt} timed out after {timeout}s", flush=True)
        time.sleep(5)
    raise SystemExit(f"FAILED {mode} {rpath}")


def p(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


if len(sys.argv) > 1 and sys.argv[1] == "full":   # FULL-fit inputs (feature blocks for all train + test rows)
    FROM_BRUNO = [f"feat/FULL/{b}{s}" for b in ("emb_cross", "latent", "emb_pca") for s in (".json", "_tr.npy", "_te.npy")]
jobs = []                                    # (remote path, local file)
for rp in FROM_BRUNO:
    lp = ST / rp; lp.parent.mkdir(parents=True, exist_ok=True)
    want = int(run("modal-acct-b", "size", rp, timeout=120))
    if not (lp.exists() and lp.stat().st_size == want):
        p("get", rp, want); run("modal-acct-b", "get", rp, lp, timeout=900)
    assert lp.stat().st_size == want, (rp, lp.stat().st_size, want); jobs.append((rp, lp))
for rp, lp in FROM_LOCAL.items():
    jobs.append((rp, lp))
p("downloads ok; uploading", len(jobs), "files")
for rp, lp in jobs:
    have = int(run("modal-acct-k", "size", rp, timeout=120))
    if have == lp.stat().st_size:
        p("skip (on krishna)", rp); continue
    p("put", rp, lp.stat().st_size); run("modal-acct-k", "put", rp, lp, timeout=1800)
    got = int(run("modal-acct-k", "size", rp, timeout=120)); assert got == lp.stat().st_size, (rp, got)
p("STAGED")
