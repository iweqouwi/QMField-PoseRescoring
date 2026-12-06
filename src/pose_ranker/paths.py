"""Path resolution for the pose-ranking release.

Every path can be overridden by an environment variable so the code can run
against a copy of the archive without editing sources.  Defaults are relative
to the repository root, so a fresh clone reproduces the reported evaluations
without any configuration.

================================  ==============================================
env var                           default
================================  ==============================================
``POSE_RANKER_ROOT``              repository root (``src/..``)
``POSE_RANKER_E2``                ``<root>/data/e2``
``POSE_RANKER_DEV``               ``<root>/data/development`` (not shipped)
``POSE_RANKER_DESIGN``            ``<root>/data/design`` (not shipped)
``POSE_RANKER_GATED``             ``<root>/data/e2`` (``eligibility.csv``)
``POSE_RANKER_EVIDENCE``          ``<root>/evidence/FINAL_20261028/evidence``
``POSE_RANKER_MODELS``            ``<root>/models``
``POSE_RANKER_POOL``              ``<root>/data/prepared`` (not shipped)
``POSE_RANKER_LIGHTGBM``          ``<root>/vendor/lightgbm`` (optional pin)
``POSE_RANKER_CASF``              ``<root>/data/casf``
``POSE_RANKER_QUANTUM_EVIDENCE``  ``<root>/data/quantum_evidence``
``POSE_RANKER_ATOMTYPE_MAPPING``  ``<root>/external/.../atomtype_mapping.json``
``POSE_RANKER_BASELINES``         ``<root>/data/baselines`` (see ``baselines.paths``)
================================  ==============================================

What is shipped and what is not
-------------------------------
The release carries the frozen E2 tensors (``data/e2``), the CASF-2016 L2
projection, RMSD pools and folds (``data/casf``), the baseline score caches
(``data/baselines``) and the immutable evidence archive.  The development
tensors (``data/development``) and the prepared pool (``data/prepared``) are
not included: ``train``, ``split`` and ``tensors`` therefore need the QMField
archive (https://doi.org/10.5281/zenodo.22144811) or the production pipeline.
The two reported evaluations and single-case inference run on the shipped data.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get(
    'POSE_RANKER_ROOT', Path(__file__).resolve().parents[2])).resolve()

#: production-pipeline state root; used only by paths that are not shipped
from pipeline_state import STATE_ROOT  # noqa: E402  (path constant only)

#: development tensors (training pool of the delivered weights), not evaluation
DEV = Path(os.environ.get('POSE_RANKER_DEV', ROOT / 'data/development'))
#: E2 405-case isolation round (tensors, candidate list, isolation + cohort locks)
E2 = Path(os.environ.get('POSE_RANKER_E2', ROOT / 'data/e2'))
#: four-layer isolation inputs (not shipped; the certificate is in ``data/e2``)
DESIGN = Path(os.environ.get('POSE_RANKER_DESIGN', ROOT / 'data/design'))
#: exposure disclosure (``eligibility.csv`` ships inside ``data/e2``)
GATED = Path(os.environ.get('POSE_RANKER_GATED', E2))
#: immutable evidence produced by the evaluation code
EVIDENCE = Path(os.environ.get(
    'POSE_RANKER_EVIDENCE', ROOT / 'evidence/FINAL_20261028/evidence'))
#: delivered LightGBM boosters
MODELS = Path(os.environ.get('POSE_RANKER_MODELS', ROOT / 'models'))
#: the single growing prepared pool (not shipped)
POOL = Path(os.environ.get('POSE_RANKER_POOL', ROOT / 'data/prepared'))
#: optional pinned LightGBM wheel directory; pip-installed LightGBM works too
LIGHTGBM = Path(os.environ.get('POSE_RANKER_LIGHTGBM',
                               ROOT / 'vendor/lightgbm'))
#: where training writes boosters / scores by default
OUT = Path(os.environ.get('POSE_RANKER_OUT', ROOT / 'runs/model'))

# --- development tensors (training pool of the delivered models) -----------
DEV_FEATURES = DEV / 'features_ext.npz'
DEV_RESIDUE = DEV / 'residue_g_ext.npz'
DEV_LABELS = DEV / 'labels_ext.npz'
DEV_IDS = DEV / 'ids_ext.json'
DEV_CASES = DEV / 'round_cases.csv'
DEV_LIGANDS = DEV / 'round_ligands.csv'
DEV_RECEPTORS = DEV / 'round_receptors.csv'
DEV_CHAINS = DEV / 'chains_all.fasta'

# --- E2 tensors (405-case round) -------------------------------------------
E2_FEATURES = E2 / 'e2_features.npz'
E2_RESIDUE = E2 / 'e2_residue_g.npz'
E2_LABELS = E2 / 'e2_labels.npz'
E2_IDS = E2 / 'e2_ids.json'
E2_CANDIDATES = E2 / 'e2_candidates.csv'
E2_ISOLATION = E2 / 'e2_isolation.json'
E2_COHORT_LOCK = E2 / 'e2_cohort_lock.json'
E2_COHORT_CSV = E2 / 'e2_cohort.csv'
E2_RESIDUE_DIR = E2 / '_residue'

# --- isolation / disclosure inputs -----------------------------------------
CLEAN_CANDIDATES = DESIGN / 'public_clean_expanded.csv'
GATED_ELIGIBILITY = GATED / 'eligibility.csv'
#: DeepRMSD atom-type mapping used by the 1,470-d residue block.  Only needed
#: when rebuilding the residue block from the production pool.
ATOMTYPE_MAPPING = Path(os.environ.get(
    'POSE_RANKER_ATOMTYPE_MAPPING',
    ROOT / 'external/DeepRMSD-Vina_Optimization-master/scoring/scripts'
           '/atomtype_mapping.json'))

#: locked E2 predictions and metrics
E2_OUT = E2 / 'eval_e2'
E2_SLIM_OUT = E2 / 'eval_e2_slim'

# --- CASF-2016 docking-power L2 (285 targets) ------------------------------
#: frozen quantum-evidence round: CASF feature archive + case metadata
QUANTUM_EVIDENCE = Path(os.environ.get(
    'POSE_RANKER_QUANTUM_EVIDENCE', ROOT / 'data/quantum_evidence'))
#: locked label-free projections and the official RMSD pools
CASF_STATE = Path(os.environ.get('POSE_RANKER_CASF', ROOT / 'data/casf'))
CASF_PROJECTION = CASF_STATE / 'casf_projection'
CASF_INPUT_LOCK = CASF_PROJECTION / 'input_lock.json'
CASF_POOLS = CASF_STATE / 'pools'
CASF_FOLDS = CASF_STATE / 'folds_285.csv'
#: locked CASF predictions produced by ``pose_ranker.evaluate.score_casf``
CASF_OUT = E2 / 'eval_casf'
# --- delivered models ------------------------------------------------------
DELIVERED = {'VG2QI': MODELS / 'VG2QI', 'VQ_L3': MODELS / 'VQ_L3'}


def add_lightgbm_path() -> None:
    """Put an optional pinned LightGBM directory on ``sys.path``.

    The release works with a normal ``pip install lightgbm``; the hook exists
    only for a wheel directory supplied through ``POSE_RANKER_LIGHTGBM``.
    """
    import sys
    if LIGHTGBM.is_dir() and str(LIGHTGBM) not in sys.path:
        sys.path.insert(0, str(LIGHTGBM))


def booster_path(model: str, seed: int, arm: str | None = None) -> Path:
    """Path of one delivered booster.

    ``model='VG2QI'`` -> ``models/VG2QI/model_VG2QI_seed42.txt``
    ``model='VQ_L3'`` -> ``models/VQ_L3/model_VQ_L3_seed42.txt``
    """
    arm = arm or model
    return DELIVERED[model] / f'model_{arm}_seed{seed}.txt'
