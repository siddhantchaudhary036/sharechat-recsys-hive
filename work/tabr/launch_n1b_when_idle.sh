#!/bin/bash
# Queue N1b v2 behind any running Modal job (hive rule: 1 GPU job at a time across ALL profiles). Gives up at 21:00 IST.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
busy() { local t=0; for p in siddhantchaudhary036 modal-acct-main modal-acct-a modal-acct-s modal-acct-b modal-acct-k; do
  t=$((t + $(MODAL_PROFILE=$p modal container list 2>&1 | grep -c "ta-"))); done; echo $t; }
while true; do
  n=$(busy)
  if [ "$n" -eq 0 ]; then MODAL_PROFILE=modal-acct-b python n1b_modal.py launch v2; echo "$(date +%H:%M) launched"; break; fi
  if [ "$(date +%H%M)" -ge 2100 ]; then echo "$(date +%H:%M) gave up: still $n containers busy"; break; fi
  echo "$(date +%H:%M) waiting: $n containers running"; sleep 180
done
