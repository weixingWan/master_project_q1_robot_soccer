#!/bin/bash
set -euo pipefail
while [ ! -f runs/local-confirm/false-positive-replay/summary.json ]; do sleep 2; done
./run.sh local/precision.py > local/precision-fit.log 2>&1
if [ -f local/high-precision.pt ]; then ./run.sh local/precision_panel.py high-precision > local/precision-check.log 2>&1; fi
