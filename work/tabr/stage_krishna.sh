#!/bin/bash
# Stage the N1b V2 inputs on krishna's own sid-sharechat volume (bruno has no credit; Modal jobs cannot read across
# workspaces). Train-side cache comes from the identical local copies in out/sid (sizes verified 17:25), the rest from bruno.
set -e
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
ST=out/tabr/krishna_stage; mkdir -p $ST/cache $ST/feat/V2 $ST/results/CV $ST/tabr2/n1/V2
B() { MODAL_PROFILE=modal-acct-b modal volume get --force sid-sharechat "$1" "$2" >/dev/null; }
B cache/meta.json $ST/cache/
for b in emb_cross latent emb_pca; do B feat/V2/$b.json $ST/feat/V2/; B feat/V2/${b}_tr.npy $ST/feat/V2/; done
B results/CV/1771ead8__V2.json $ST/results/CV/
for f in prune_s0.ubj prune_s1.ubj prune.json prune_va.npy; do B tabr2/n1/V2/$f $ST/tabr2/n1/V2/; done
echo "$(date +%H:%M) downloaded"; ls -la $ST/feat/V2
K() { MODAL_PROFILE=modal-acct-k modal volume put --force sid-sharechat "$1" "$2" >/dev/null; echo "$(date +%H:%M) put $2"; }
MODAL_PROFILE=modal-acct-k modal volume create sid-sharechat 2>/dev/null || true
K $ST/cache/meta.json cache/meta.json
for f in y.npy tr_tms.npy tr_codes.npy tr_embnull.npy tr_emb.npy tr_num.npy; do K out/sid/$f cache/$f; done
for b in emb_cross latent emb_pca; do K $ST/feat/V2/$b.json feat/V2/$b.json; K $ST/feat/V2/${b}_tr.npy feat/V2/${b}_tr.npy; done
K $ST/results/CV/1771ead8__V2.json results/CV/1771ead8__V2.json
for f in prune_s0.ubj prune_s1.ubj prune.json prune_va.npy; do K $ST/tabr2/n1/V2/$f tabr2/n1/V2/$f; done
echo "$(date +%H:%M) STAGED"
