#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")" && pwd)
axrun=${1:-/data/junda/work/qsmall/inkling/axrun64/axrun64}
reps=${2:-20}
AXRUN_OUT="$here" "$axrun" "$here/$(python3 -c "import json;print(json.load(open('$here/io.json'))['axmodel'])")" "$here/in" "$reps"
python3 "$here/cmp.py" "$here"
