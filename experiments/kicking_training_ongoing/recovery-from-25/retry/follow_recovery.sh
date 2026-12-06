#!/bin/bash
set -euo pipefail
./run.sh strict.py > strict.log 2>&1
./run.sh aftertouch.py > aftertouch.log 2>&1
./run.sh fit_rescue.py > online-fit.log 2>&1
