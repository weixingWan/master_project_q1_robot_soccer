#!/bin/bash
set -euo pipefail
while [ ! -f runs/confirmation/parent/summary.json ]; do sleep 4; done
nice -n 10 ./run.sh check_retrieved.py > retrieval-test.log 2>&1
python3 paired.py
