#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export LB_WORKSPACE="${LB_WORKSPACE:-$([ -d "$HERE/workspace" ] && echo "$HERE/workspace" || echo /task)}"
python3 "$HERE/tests/test_outputs.py"
