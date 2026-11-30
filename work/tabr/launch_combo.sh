#!/bin/bash
# C23 (tabr reopen): combination of the kept single ideas = B2 (past_gap 24h + gap_emb) + B3 (cf user/video contexts).
# Waits until NO profile has a running container (serialization rule), then spawns on the deployed tabr2-screen.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
busy() { local t=0; for p in siddhantchaudhary036 modal-acct-main modal-acct-a modal-acct-s modal-acct-b modal-acct-k; do
  t=$((t + $(MODAL_PROFILE=$p modal container list 2>&1 | grep -c "ta-"))); done; echo $t; }
while [ "$(busy)" -gt 0 ]; do echo "$(date +%H:%M) waiting: a GPU job is running"; sleep 120; done
JOBS='[{"fold":"V2","name":"C23_past_cf","seeds":[0,1],"cfg":{"ext":true,"past_gap":24.0,"gap_emb":true,"cf":true}}]'
MODAL_PROFILE=modal-acct-b python tabr_modal.py launch V2 0,1 "$JOBS"
echo "$(date +%H:%M) launched C23"
