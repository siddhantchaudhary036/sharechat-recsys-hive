#!/bin/sh
# Wait for the 3 lgb-dup54 V2 runs on chow, pull them to out/lgbdup/, score. Usage (repo root): sh work/lgbdup/fetch_eval.sh
export MSYS_NO_PATHCONV=1 PYTHONIOENCODING=utf-8 PYTHONUTF8=1 MODAL_PROFILE=modal-acct-c
mkdir -p out/lgbdup
while :; do
  n=0
  for v in c0 c1 c2; do
    [ -f "out/lgbdup/lgb31ord_$v/predictions/lgb31ord_${v}_valid.npy" ] && { n=$((n+1)); continue; }
    if modal volume ls ts-sharechat "/lgbdup/lgb31ord_$v/predictions" 2>/dev/null | grep -q valtest; then
      modal volume get --force ts-sharechat "/lgbdup/lgb31ord_$v" out/lgbdup/ >/dev/null 2>&1 && echo "$(date +%H:%M) got $v" && n=$((n+1))
    fi
  done
  [ $n -ge 3 ] && break
  [ "$(date +%H%M)" -ge 2345 ] && { echo "deadline cut, have $n"; break; }
  sleep 30
done
modal volume get --force ts-sharechat /lgbdup/logs out/lgbdup/ >/dev/null 2>&1
python work/lgbdup/eval_lgbdup.py
