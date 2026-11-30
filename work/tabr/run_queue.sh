#!/bin/bash
# Run arms one after another; each arm = its folds as parallel processes (4 threads each).
# Line format in the queue file:  ARM|FOLDS|SEEDS|key=val key=val ...
cd "$(dirname "$0")"
Q=${1:-queue.txt}
while IFS='|' read -r arm folds seeds sets; do
  [ -z "$arm" ] && continue; [[ "$arm" == \#* ]] && continue
  echo "$(date +%H:%M) start $arm ($folds) $sets"
  for f in ${folds//,/ }; do
    python -u tabr_local.py --arm "$arm" --folds "$f" --seeds "$seeds" --threads 4 --set $sets > "logs/${arm}_${f}.log" 2>&1 &
  done
  wait
  echo "$(date +%H:%M) done $arm"; grep -h "ep5\|ep7\|ep9" logs/${arm}_*.log | tail -8
done < "$Q"
