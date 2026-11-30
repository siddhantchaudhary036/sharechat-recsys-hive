"""Fetch zoo-2 outputs from the Modal volume and build the OOF pool
manifest + the results.md zoo-2 table — ShareChat RecSys.

Run on the Lenovo inside the repo (profile with credit; the zoo-2 runs
live in the modal-acct-main workspace):

    set MODAL_PROFILE=modal-acct-main
    set PYTHONIOENCODING=utf-8
    python work\gbdt-zoo\fetch_and_manifest.py

Downloads /oof-pool from the sharechat-data volume into work/oof_pool/,
copies oof_/test_ prediction files flat into work/oof_pool/ (NOT committed
— predictions are artifacts, logged by hash), writes manifest.csv, and
regenerates the zoo-2 section of work/gbdt-zoo/results.md between the
ZOO2-START / ZOO2-END markers. Idempotent.
"""
import csv
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
POOL = os.path.join(REPO, "work", "oof_pool")
RAW = os.path.join(POOL, "_raw")
RESULTS = os.path.join(HERE, "results.md")


def main():
    os.makedirs(RAW, exist_ok=True)
    r = subprocess.run(["modal", "volume", "get", "--force", "sharechat-data",
                        "/oof-pool", RAW], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    print((r.stdout or "")[-2000:])
    if r.returncode != 0:
        print((r.stderr or "")[-2000:])
        sys.exit(1)

    # `modal volume get` nests the folder: files land in RAW/oof-pool/
    src_dir = os.path.join(RAW, "oof-pool")
    if not os.path.isdir(src_dir):
        src_dir = RAW
    rows = []
    for name in sorted(os.listdir(src_dir)):
        if not (name.startswith("zoo2_") and name.endswith(".json")):
            continue
        with open(os.path.join(src_dir, name)) as f:
            res = json.load(f)
        tag = res["tag"]
        if res.get("status") == "error":
            rows.append({"tag": tag, "status": "error",
                         "error": res.get("error", "")[-300:]})
            continue
        for kind in ("oof", "test"):
            src = os.path.join(src_dir, f"{kind}_{tag}.npy")
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(POOL, f"{kind}_{tag}.npy"))
        rows.append({
            "tag": tag, "class": res["lib"], "view": res["view"],
            "loss": res.get("objective", "binary"),
            "params": json.dumps(res["params"], sort_keys=True),
            "seed": res["seed"],
            "cv_mean": f"{res['cv_mean']:.5f}",
            "cv_std": f"{res['cv_std']:.5f}",
            "oof_auc": f"{res['oof_auc']:.5f}",
            "tail_auc": f"{res['tail_oot_auc']:.5f}",
            "nfeat": res["nfeat"], "elapsed_s": res["elapsed_s"],
            "oof_file": f"oof_{tag}.npy", "test_file": f"test_{tag}.npy",
            "oof_sha256": res["oof_sha256"], "test_sha256": res["test_sha256"],
            "status": "done",
        })

    cols = ["tag", "class", "view", "loss", "params", "seed", "cv_mean",
            "cv_std", "oof_auc", "tail_auc", "nfeat", "elapsed_s",
            "oof_file", "test_file", "oof_sha256", "test_sha256", "status"]
    with open(os.path.join(POOL, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(f"manifest: {len(rows)} legs")

    # regenerate the results.md zoo-2 section between markers
    lines = ["<!-- ZOO2-START -->",
             "## Zoo-2 spam grid (Modal, shared harness folds)",
             "",
             "Every leg: 5 time-block folds + tail-OOT, test preds = fold-model",
             "mean. Raw probabilities only (no rank transforms). Pool manifest:",
             "work/oof_pool/manifest.csv.",
             "",
             "| tag | class | view | loss | seed | CV mean±std | OOF AUC | tail-OOT | status |",
             "|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        if row["status"] == "error":
            lines.append(f"| {row['tag']} | | | | | | | | FAILED |")
        else:
            lines.append(
                f"| {row['tag']} | {row['class']} | {row['view']} | "
                f"{row['loss']} | {row['seed']} | "
                f"{row['cv_mean']}±{row['cv_std']} | {row['oof_auc']} | "
                f"{row['tail_auc']} | done |")
    lines += ["", "<!-- ZOO2-END -->", ""]
    section = "\n".join(lines)

    with open(RESULTS, encoding="utf-8") as f:
        text = f.read()
    if "<!-- ZOO2-START -->" in text:
        pre = text.split("<!-- ZOO2-START -->")[0]
        post = text.split("<!-- ZOO2-END -->", 1)[1]
        text = pre + section + post.lstrip("\n")
    else:
        text = text.rstrip("\n") + "\n\n" + section
    with open(RESULTS, "w", encoding="utf-8") as f:
        f.write(text)
    print("results.md zoo-2 section updated")


if __name__ == "__main__":
    main()
