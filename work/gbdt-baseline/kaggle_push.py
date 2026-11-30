#!/usr/bin/env python3
"""Push a Kaggle kernel linked to the sharechat competition data.
Usage: kaggle_push.py <slug> <title> <code-file> [--gpu]
Based on the custom.kaggle connector credential pattern (surrogate, never the raw token).
"""
import json, sys
sys.path.insert(0, "/home/hatch/workspace/custom-connectors/custom.kaggle/bin")
import importlib.util
spec = importlib.util.spec_from_file_location("kk", "/home/hatch/workspace/custom-connectors/custom.kaggle/bin/kaggle_kernel.py")
# reuse call() from the helper without running main
src = open("/home/hatch/workspace/custom-connectors/custom.kaggle/bin/kaggle_kernel.py").read().replace('if __name__ == "__main__":\n    main()', "")
ns = {}
exec(src, ns)
call = ns["call"]

slug, title, code_file = sys.argv[1], sys.argv[2], sys.argv[3]
payload = {
    "slug": slug, "newTitle": title,
    "text": open(code_file).read(),
    "language": "python", "kernelType": "script",
    "isPrivate": True,
    "enableGpu": "--gpu" in sys.argv,
    "enableTpu": False, "enableInternet": False,
    "datasetDataSources": [], "competitionDataSources": ["sharechat"],
    "kernelDataSources": [], "modelDataSources": [],
    "categoryIds": [],
}
status, out = call("POST", "https://www.kaggle.com/api/v1/kernels/push", payload)
print(json.dumps({"status": status, "result": out}, indent=2)[:1500])
