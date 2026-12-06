#!/usr/bin/env bash
# Common environment for every script in this directory.
# Source it, do not execute it:
#
#     source scripts/env.sh
#
# All variables are defaults; export your own before sourcing to override.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO_ROOT

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

export POSE_RANKER_ROOT="$REPO_ROOT"
export POSE_RANKER_E2="$REPO_ROOT/data/e2"
export POSE_RANKER_CASF="$REPO_ROOT/data/casf"
export POSE_RANKER_QUANTUM_EVIDENCE="$REPO_ROOT/data/quantum_evidence"
export POSE_RANKER_BASELINES="$REPO_ROOT/data/baselines"
export POSE_RANKER_EVIDENCE="$REPO_ROOT/evidence/FINAL_20261028/evidence"
export POSE_RANKER_MODELS="$REPO_ROOT/models"
export POSE_RANKER_DEV="$REPO_ROOT/data/development"
export POSE_RANKER_POOL="$REPO_ROOT/data/prepared"
export POSEOPS_STATE_ROOT="$REPO_ROOT/state"

#: interpreter; override with ``PYTHON=/path/to/python``
if [ -z "${PYTHON:-}" ]; then
    if command -v python >/dev/null 2>&1; then
        PYTHON=python
    elif command -v python3 >/dev/null 2>&1; then
        PYTHON=python3
    else
        echo "no Python interpreter found; set PYTHON=/path/to/python" >&2
        return 1
    fi
fi
export PYTHON
