#!/bin/bash
# B1b (tabr reopen): resid arm with a normally initialised head (B1's zero-init head learned ~0 correction).
# Waits for the B-chain's last job (B0_ctrl) to finish and for NO profile to have a running container (serialization
# rule), then redeploys tabr2-screen (resid_zero_init flag) and spawns B1b alone.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 MODAL_IMAGE_BUILDER_VERSION=2025.06
busy() { local t=0; for p in siddhantchaudhary036 modal-acct-main modal-acct-a modal-acct-s modal-acct-b modal-acct-k; do
  t=$((t + $(MODAL_PROFILE=$p modal container list 2>&1 | grep -c "ta-"))); done; echo $t; }
until MODAL_PROFILE=modal-acct-b modal volume ls sid-sharechat tabr2/B0_ctrl/V2 2>/dev/null | grep -q s1_done.json; do sleep 180; done
echo "$(date +%H:%M) B0_ctrl done"
while [ "$(busy)" -gt 0 ]; do echo "$(date +%H:%M) waiting: a GPU job is running"; sleep 120; done
for i in 1 2 3; do MODAL_PROFILE=modal-acct-b modal deploy tabr_modal.py > logs/deploy_b1b.log 2>&1 && break; sleep 30; done
tail -2 logs/deploy_b1b.log
JOBS='[{"fold":"V2","name":"B1b_resid_init","seeds":[0,1],"cfg":{"ext":true,"resid":true,"resid_zero_init":false}}]'
MODAL_PROFILE=modal-acct-b python tabr_modal.py launch V2 0,1 "$JOBS"
echo "$(date +%H:%M) launched B1b"
