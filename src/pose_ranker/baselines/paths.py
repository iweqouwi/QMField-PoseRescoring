"""Where baseline score caches live.

Every path is environment-overridable so the caches can move without touching
code.  The caches themselves are *evidence*: they are the per-pose numbers the
comparison tables were computed from, so they live next to the other pipeline
state rather than inside the archive (which the archive's own manifest would
then have to bind, and per-pose scores change whenever a baseline is re-run).

===========================  ==========================================
env var                       default
===========================  ==========================================
``POSE_RANKER_BASELINES``     ``$POSEOPS_STATE_ROOT/baselines``
===========================  ==========================================

Each cohort owns one directory::

    baselines/
    ├── casf_l2/         CASF-2016 L2 (285 targets): per-target JSON per family
    ├── e2_405/          E2 cohort: per-pose JSON per case per family
    └── gnina_leakage_audit/   GNINA training-set overlap audit + its scripts

Inside a cohort, one subdirectory per **family** (``gnina``, ``genscore``, ...),
and inside that one JSON per case.  ``vina.csv`` is the only flat file: Vina is
one number per pose and does not need a document per case.
"""
from __future__ import annotations

import os
from pathlib import Path

from ..paths import STATE_ROOT

BASELINES_ROOT = Path(os.environ.get(
    'POSE_RANKER_BASELINES', STATE_ROOT / 'baselines'))

#: per-cohort score caches
COHORT_ROOT = {name: BASELINES_ROOT / name
               for name in ('casf_l2', 'e2_405')}

#: GNINA training-set overlap audit (four layers) and the scripts that produced it
LEAKAGE_AUDIT = BASELINES_ROOT / 'gnina_leakage_audit'
LEAKAGE_AUDIT_JSON = LEAKAGE_AUDIT / 'four_layer_audit.json'
LEAKAGE_SENSITIVITY_JSON = LEAKAGE_AUDIT / 'sensitivity.json'

#: CrossDocked2020 v1.3 type lists, needed to recompute the overlap audit
CROSSDOCKED_TYPES = LEAKAGE_AUDIT / 'types'
CROSSDOCKED_ARCHIVE = LEAKAGE_AUDIT / 'cd2020_v13_types.tgz'


def cache_family(cohort: str, family: str | None) -> Path | None:
    """Directory holding one family's per-case JSON inside a cohort."""
    if family is None:
        return None
    return COHORT_ROOT[cohort] / family


def vina_csv(cohort: str) -> Path:
    return COHORT_ROOT[cohort] / 'vina.csv'


def cohort_present(cohort: str) -> bool:
    root = COHORT_ROOT[cohort]
    return root.is_dir() and (any(p.is_dir() for p in root.iterdir()) or vina_csv(cohort).is_file())


def inventory() -> dict[str, dict]:
    """Per-cohort, per-family file counts — what is actually on disk."""
    out = {}
    for cohort, root in COHORT_ROOT.items():
        if not root.is_dir():
            out[cohort] = dict(present=False)
            continue
        families = {}
        for child in sorted(root.iterdir()):
            if child.is_dir():
                # ``inputs.json`` is an index, not a per-case score
                families[child.name] = sum(1 for f in child.glob('*.json')
                                           if f.name != 'inputs.json')
        out[cohort] = dict(present=True, families=families,
                           vina=vina_csv(cohort).is_file())
    return out
