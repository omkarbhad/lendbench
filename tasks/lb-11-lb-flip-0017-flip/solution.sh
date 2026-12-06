#!/bin/bash
# Oracle: decides with the policy module over tool outputs (see solution/oracle_agent.py)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export LB_WORKSPACE="${LB_WORKSPACE:-$([ -d "$HERE/workspace" ] && echo "$HERE/workspace" || echo /task)}"
PYTHONPATH="$LB_WORKSPACE" python3 "$HERE/solution/oracle_agent.py" LB-FLIP-0017
