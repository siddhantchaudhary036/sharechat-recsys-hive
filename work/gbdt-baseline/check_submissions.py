#!/usr/bin/env python3
"""List our ShareChat submissions with public scores via the Kaggle API."""
import json, sys, urllib.request, urllib.error
sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import add_surrogate_to_request, read_json_response

HOSTS = ["www.kaggle.com", "api.kaggle.com"]
req = urllib.request.Request(
    "https://www.kaggle.com/api/v1/competitions/submissions/list/sharechat", method="GET")
add_surrogate_to_request(req, "custom.kaggle", allowed_hosts=HOSTS)
try:
    with urllib.request.urlopen(req, timeout=90) as r:
        subs = read_json_response(r)
    print(json.dumps(subs, indent=2))
except urllib.error.HTTPError as e:
    print("HTTP", e.code, e.read().decode("utf-8", "replace")[:500])
