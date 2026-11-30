#!/usr/bin/env python3
"""Submit a submission.csv to the ShareChat competition via the Kaggle API.
Usage: submit.py <submission.csv> <message>
Uses the custom.kaggle surrogate credential pattern.
"""
import sys, os, json, uuid, urllib.request, urllib.error
sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import add_surrogate_to_request, read_json_response

HOSTS = ["www.kaggle.com", "api.kaggle.com"]
COMP = "sharechat"

def main():
    path, message = sys.argv[1], sys.argv[2]
    data = open(path, "rb").read()
    print(f"file {path} bytes={len(data)}")
    boundary = uuid.uuid4().hex
    body = b""
    def field(name, value):
        nonlocal body
        body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode()
    def filefield(name, filename, content):
        nonlocal body
        body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\nContent-Type: text/csv\r\n\r\n".encode()
        body += content + b"\r\n"
    field("fileName", os.path.basename(path))
    field("submitDescription", message)
    filefield("file", os.path.basename(path), data)
    body += f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"https://www.kaggle.com/api/v1/competitions/submit/{COMP}",
                                 data=body, method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    add_surrogate_to_request(req, "custom.kaggle", allowed_hosts=HOSTS)
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            print(r.status, json.dumps(read_json_response(r))[:1000])
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read().decode("utf-8", "replace")[:1000])

if __name__ == "__main__":
    main()
