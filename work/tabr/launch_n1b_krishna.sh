#!/bin/bash
# After stage_krishna.sh finishes: deploy tabr-n1b on krishna, wait until NO profile has a running container, launch v2.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 MODAL_IMAGE_BUILDER_VERSION=2025.06
until grep -q STAGED logs/stage_krishna.log; do
  if [ "$(date +%H%M)" -ge 2030 ]; then echo "staging not done by 20:30"; exit 1; fi
  sleep 30; done
echo "$(date +%H:%M) staged"
for i in 1 2 3; do MODAL_PROFILE=modal-acct-k modal deploy n1b_modal.py > logs/deploy_n1b_krishna.log 2>&1 && break; sleep 30; done
tail -1 logs/deploy_n1b_krishna.log
busy() { local t=0; for p in siddhantchaudhary036 modal-acct-main modal-acct-a modal-acct-s modal-acct-b modal-acct-k; do
  t=$((t + $(MODAL_PROFILE=$p modal container list 2>&1 | grep -c "ta-"))); done; echo $t; }
while true; do
  n=$(busy)
  if [ "$n" -eq 0 ]; then MODAL_PROFILE=modal-acct-k python n1b_modal.py launch v2; echo "$(date +%H:%M) launched"; break; fi
  if [ "$(date +%H%M)" -ge 2100 ]; then echo "$(date +%H:%M) gave up: $n containers busy"; break; fi
  echo "$(date +%H:%M) waiting: $n containers running"; sleep 120
done
