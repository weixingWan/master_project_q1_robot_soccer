#!/usr/bin/env bash
set -eu
PY="$1"
while [ ! -f before/16402601/result.json ]; do sleep 2; done
"$PY" fit.py --before > pre-fit.log 2>&1
"$PY" panel.py select reused > resumed.log 2>&1
"$PY" panel.py all-layout release-damp > independent.log 2>&1
"$PY" panel.py select pre-release-damp > pre-select.log 2>&1
"$PY" panel.py all-layout pre-release-damp > pre-independent.log 2>&1
