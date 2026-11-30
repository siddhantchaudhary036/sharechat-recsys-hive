#!/bin/bash
# Exit (to notify) when the next N1b milestone appears in the krishna app logs. Arg 1: milestone regex.
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 MODAL_PROFILE=modal-acct-k
APP=ap-Pu6k0tJ4Us7pOnQw4iAUtx
for i in $(seq 1 60); do
  L=$(timeout 60 modal app logs $APP 2>&1 | grep -E "^[0-9]{2}:[0-9]{2}:[0-9]{2} |Traceback|Error")
  if echo "$L" | grep -q -E "$1|Traceback|Runner failed"; then break; fi
  sleep 120
done
echo "$L" | grep -v "  knn" | tail -14; date +%H:%M
