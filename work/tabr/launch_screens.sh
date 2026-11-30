#!/bin/bash
# Reopened tabr ideas (Siddhant 25 Nov 02:40): 4 single-idea screens on V2, 2 seeds each, ONE container, in order.
# Deploys the ext image only after the FULL fit's container is gone, then launches only when NO profile has a running
# container (serialization rule). Jobs: B1 resid, B2 past-gap+gap-emb, B3 cf contexts, B4 key on top-200 features.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 MODAL_IMAGE_BUILDER_VERSION=2025.06
busy() { local t=0; for p in siddhantchaudhary036 modal-acct-main modal-acct-a modal-acct-s modal-acct-b modal-acct-k; do
  t=$((t + $(MODAL_PROFILE=$p modal container list 2>&1 | grep -c "ta-"))); done; echo $t; }
# ext image already deployed 03:09 (logs/deploy_ext.log)
# merge session request (03:14): hold until after 05:10 IST (its serial chain includes modal-acct-c, which is not a
# profile on this PC, so the idle check below cannot see it).
until [ "$(date +%H%M)" -ge 0510 ] && [ "$(date +%H%M)" -lt 1200 ]; do sleep 120; done
echo "$(date +%H:%M) past 05:10 hold"
while [ "$(busy)" -gt 0 ]; do echo "$(date +%H:%M) waiting: another GPU job is running"; sleep 180; done
JOBS='[{"fold":"V2","name":"B1_resid","seeds":[0,1],"cfg":{"ext":true,"resid":true}},
 {"fold":"V2","name":"B2_past","seeds":[0,1],"cfg":{"ext":true,"past_gap":24.0,"gap_emb":true}},
 {"fold":"V2","name":"B3_cf","seeds":[0,1],"cfg":{"ext":true,"cf":true}},
 {"fold":"V2","name":"B4_keyf","seeds":[0,1],"cfg":{"ext":true,"key_feats":200}},
 {"fold":"V2","name":"B0_ctrl","seeds":[0,1],"cfg":{"ext":true}}]'
MODAL_PROFILE=modal-acct-b python tabr_modal.py launch V2 0,1 "$JOBS"
echo "$(date +%H:%M) launched screens"
