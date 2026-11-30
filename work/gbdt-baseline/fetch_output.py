#!/usr/bin/env python3
"""Fetch a kernel's output: print log tails and download output files.
Usage: fetch_output.py <slug> <outdir>
"""
import json, os, sys, urllib.request, urllib.parse, urllib.error
sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import add_surrogate_to_request, read_json_response

HOSTS = ["www.kaggle.com", "api.kaggle.com"]
slug, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir, exist_ok=True)
q = urllib.parse.urlencode({"userName": "siddhant1104", "kernelSlug": slug})
req = urllib.request.Request(f"https://www.kaggle.com/api/v1/kernels/output?{q}", method="GET")
add_surrogate_to_request(req, "custom.kaggle", allowed_hosts=HOSTS)
with urllib.request.urlopen(req, timeout=120) as r:
    out = read_json_response(r)
with open(os.path.join(outdir, "output_raw.json"), "w") as f:
    json.dump(out, f)
log = out.get("log", "")
entries = json.loads(log) if isinstance(log, str) and log else []
text = "".join(e.get("data", "") for e in entries if e.get("stream_name") == "stdout")
err = "".join(e.get("data", "") for e in entries if e.get("stream_name") == "stderr")
with open(os.path.join(outdir, "kernel_stdout.txt"), "w") as f:
    f.write(text)
with open(os.path.join(outdir, "kernel_stderr.txt"), "w") as f:
    f.write(err)
print("--- STDOUT tail ---"); print(text[-2000:])
print("--- STDERR tail ---"); print(err[-800:])
files = out.get("files", [])
print("files:", json.dumps(files)[:1500])
for fe in files:
    name = fe.get("fileName")
    url = fe.get("url") or fe.get("fileUrl") or fe.get("downloadUrl")
    if not name or not url:
        print("SKIP (no url):", fe); continue
    dest = os.path.join(outdir, name)
    rq = urllib.request.Request(url, method="GET")
    if urllib.parse.urlparse(url).hostname in HOSTS:
        add_surrogate_to_request(rq, "custom.kaggle", allowed_hosts=HOSTS)
    with urllib.request.urlopen(rq, timeout=600) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk: break
            f.write(chunk)
    print("downloaded", dest, os.path.getsize(dest))
