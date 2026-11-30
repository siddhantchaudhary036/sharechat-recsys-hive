#!/bin/bash
cd "$(dirname "$0")/../.."
until grep -q STAGED work/tabr/logs/stage_krishna.log; do sleep 20; done
python -u work/tabr/stage_krishna.py full > work/tabr/logs/stage_krishna_full.log 2>&1
