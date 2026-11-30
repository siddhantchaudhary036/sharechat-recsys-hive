#!/bin/bash
# Serialization rule (AGENTS.md / COMPUTE.md): launch only when NO Modal profile has a running container.
cd "$(dirname "$0")"
while true; do
  busy=0
  for p in modal-acct-b modal-acct-k modal-acct-c modal-acct-a siddhantchaudhary036 modal-acct-main; do
    c=$(MODAL_PROFILE=$p timeout 60 modal container list 2>&1 | grep -c "ta-"); busy=$((busy + c))
  done
  echo "$(date +%H:%M:%S) busy=$busy"
  [ "$busy" -eq 0 ] && break
  sleep 60
done
MODAL_PROFILE=modal-acct-b MODAL_IMAGE_BUILDER_VERSION=2025.06 python lr_offset_modal.py launch
