"""Path constants for the production pipeline state.

The production pipeline keeps its mutable state outside the code tree.  That
state is **not part of this release**; this module only exists because
``pose_ranker.paths`` imports ``STATE_ROOT`` for the paths that require the
production pool (training, tensor rebuild).  Nothing in the two reported
evaluations reads it.

Override with ``POSEOPS_STATE_ROOT`` (and the per-directory variables below)
when pointing the code at a real deployment.
"""
from __future__ import annotations

import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]

STATE_ROOT = Path(os.environ.get('POSEOPS_STATE_ROOT', _ROOT / 'state'))

CONTROL = Path(os.environ.get('POSEOPS_CONTROL_ROOT', STATE_ROOT / 'control'))
LIVE = Path(os.environ.get('POSEOPS_LIVE_ROOT', STATE_ROOT / 'live_run'))
REUSE = Path(os.environ.get('POSEOPS_REUSE_ROOT', STATE_ROOT / 'reuse'))
FIELD_PLAN = Path(os.environ.get(
    'POSEOPS_FIELD_PLAN_ROOT', STATE_ROOT / 'field_plan'))
FEATURES_MERGED = STATE_ROOT / 'features_merged'
QUANTUM_EVIDENCE = STATE_ROOT / 'quantum_evidence'
CASF = STATE_ROOT / 'casf'

REGISTRY = LIVE / 'feature_registration_v3_1' / 'aiqm_v3_b3_registry_v3_1.json'
NN_READY = REUSE / 'nn_ready.jsonl'

__all__ = ['STATE_ROOT', 'CONTROL', 'LIVE', 'REUSE', 'FIELD_PLAN',
           'FEATURES_MERGED', 'QUANTUM_EVIDENCE', 'CASF', 'REGISTRY', 'NN_READY']
