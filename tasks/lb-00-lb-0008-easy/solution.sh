#!/bin/bash
# Oracle: uses only the six tools, decision path = labels.POLICY (single source of truth)
cd "$(dirname "$0")"
LB_DB=../../data/batches/batch-001/files.db python3 ../../scripts/oracle_agent.py LB-0008
