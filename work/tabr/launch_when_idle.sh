#!/bin/bash
# Serialization rule (AGENTS.md / COMPUTE.md): launch the FULL fit only when NO Modal profile has a running container.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 MODAL_IMAGE_BUILDER_VERSION=2025.06
while true; do
  busy=0
  for p in siddhantchaudhary036 modal-acct-main modal-acct-a modal-acct-s modal-acct-b modal-acct-k; do
    c=$(MODAL_PROFILE=$p modal container list 2>&1 | grep -c "ta-"); busy=$((busy + c))
  done
  echo "$(date +%H:%M) running containers: $busy"
  if [ "$busy" -eq 0 ]; then
    MODAL_PROFILE=modal-acct-b python tabr_modal.py launch FULL 0,1
    echo "$(date +%H:%M) launched"; exit 0
  fi
  sleep 180
done
