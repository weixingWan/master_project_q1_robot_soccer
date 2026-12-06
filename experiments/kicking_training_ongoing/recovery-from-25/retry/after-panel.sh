#!/bin/bash
set -euo pipefail
while [ ! -f paired-dev.json ]; do sleep 5; done
./run.sh rescue.py > rescue.log 2>&1
