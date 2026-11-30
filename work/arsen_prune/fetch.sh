#!/bin/sh
# Pull finished arsen-prune legs (preds, models, artifacts, logs) from chow ts-sharechat:/arsen_prune to out/arsen_prune/,
# then score them. Usage (repo root): sh work/arsen_prune/fetch.sh
export MSYS_NO_PATHCONV=1 PYTHONIOENCODING=utf-8 PYTHONUTF8=1 MODAL_PROFILE=modal-acct-c
mkdir -p out/arsen_prune
modal volume get --force ts-sharechat /arsen_prune/summary.json out/arsen_prune/summary.json >/dev/null 2>&1
for n in $(python -c "import json;print(' '.join(k for k in json.load(open('out/arsen_prune/summary.json')) if not k.startswith('features')))" 2>/dev/null); do
  [ -f "out/arsen_prune/$n/predictions/${n}_valid.npy" ] && continue
  modal volume get --force ts-sharechat "/arsen_prune/$n" out/arsen_prune/ >/dev/null 2>&1 && echo "got $n"
done
modal volume get --force ts-sharechat /arsen_prune/logs out/arsen_prune/ >/dev/null 2>&1
python work/arsen_prune/eval_twins.py 2>&1 | grep -v "^seed bags"
