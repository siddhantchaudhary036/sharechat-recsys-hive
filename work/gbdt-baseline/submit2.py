#!/usr/bin/env python3
"""Submit via the Kaggle RPC API (mirrors kaggle-api 2.2.5 competition_submit):
1) POST api.kaggle.com/v1/competitions.CompetitionApiService/StartSubmissionUpload
2) PUT file bytes to returned createUrl (200/201 = complete)
3) POST .../CreateSubmission with blobFileTokens
Usage: submit2.py <submission.csv> <message>
"""
import sys, os, json, urllib.request, urllib.error, urllib.parse
sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import add_surrogate_to_request, read_json_response

HOSTS = ["www.kaggle.com", "api.kaggle.com"]
COMP = "sharechat"
SVC = "https://api.kaggle.com/v1/competitions.CompetitionApiService"

def api_json(method, url, payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    add_surrogate_to_request(req, "custom.kaggle", allowed_hosts=HOSTS)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, read_json_response(r)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:800]

def main():
    path, message = sys.argv[1], sys.argv[2]
    size = os.path.getsize(path)
    name = os.path.basename(path)
    print(f"file {path} bytes={size}")
    st, out = api_json("POST", f"{SVC}/StartSubmissionUpload", {
        "competitionName": COMP,
        "fileName": name,
        "contentLength": size,
        "lastModifiedEpochSeconds": int(os.path.getmtime(path)),
    })
    print("StartSubmissionUpload:", st, json.dumps(out)[:500] if not isinstance(out, str) else out)
    if st != 200 or isinstance(out, str):
        sys.exit(1)
    token = out.get("token")
    create_url = out.get("createUrl")
    req = urllib.request.Request(create_url, data=open(path, "rb").read(), method="PUT")
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            print("PUT createUrl:", r.status)
            if r.status not in (200, 201):
                sys.exit(1)
    except urllib.error.HTTPError as e:
        print("PUT failed:", e.code, e.read().decode("utf-8", "replace")[:400]); sys.exit(1)
    st, out = api_json("POST", f"{SVC}/CreateSubmission", {
        "competitionName": COMP,
        "blobFileTokens": token,
        "submissionDescription": message,
    })
    print("CreateSubmission:", st, json.dumps(out)[:800] if not isinstance(out, str) else out)

if __name__ == "__main__":
    main()
