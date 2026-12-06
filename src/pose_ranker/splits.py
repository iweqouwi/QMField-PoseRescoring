"""The development split that produced the delivered boosters — frozen.

There is exactly **one evaluation set** in this project: the E2 four-layer
isolated cohort (405 cases, see :mod:`pose_ranker.cohort`).  This module covers
the other half of the picture: the data the models were *trained* on, which is
kept byte-identical so the delivered weights stay reproducible.

Roles
-----
``train`` / ``val``
    The fitting pool: 6,795 / 1,067 cases.  ``val`` was used once per arm for a
    reported sanity number and never selected an arm.
``retired_holdout``
    585 cases that were held out as a public benchmark in an earlier round.
    **No reported number comes from them any more** — the round has been
    retired in favour of E2, and its leaderboard, baseline scores and reporting
    code are gone.  They remain excluded here only so that re-running
    :mod:`pose_ranker.train` reproduces the delivered boosters bit for bit
    rather than silently training on 585 extra cases.
``excluded_contamination``
    240 cases removed because they shared a receptor cluster, an exact ligand
    identity, or an ECFP4 >= 0.70 analogue with a retired-holdout case.  Same
    reasoning: kept out to preserve the frozen weights, not used for any metric.

Why not simply train on everything except E2
--------------------------------------------
That is the natural design for a new model, and it is what a *future* model
should do.  It is not what the delivered weights did.  Rewriting the split now
would make every reported number unreproducible while looking like a harmless
cleanup, so the split is frozen and the deviation is documented instead.

Grouping
--------
The resampling unit is the **40 %-identity receptor cluster** (MMseqs2, computed
upstream into ``round_receptors.csv``), not the case.  ``dev -> train/val`` is
``sha256("expanded-v1|<cluster>")`` mapped into ``[0, 1)``; ``< 0.85`` is train.
Deterministic, cluster-level, so a receptor never straddles train and val.
"""
from __future__ import annotations

import csv
import hashlib
from collections import defaultdict

import numpy as np

from . import paths
from .features import ANALOG

#: roles in the frozen development split
ROLES = ('train', 'val', 'retired_holdout', 'excluded_contamination')
#: the two roles that enter a fit
FIT_ROLES = ('train', 'val')
#: the retired public round's own test-role name in ``round_cases.csv``
_RETIRED_TEST_ROLE = 'test'
TRAIN_FRACTION = 0.85


def _fingerprint(smiles: str):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog('rdApp.*')
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)


def development_split(root=None) -> tuple[dict[str, str], dict[str, str], dict]:
    """Return ``(roles, cluster_of_case, info)``.

    ``roles`` covers every case that has a tensor; ``cluster_of_case`` is the
    40 %-identity receptor cluster and is the only resampling unit used by the
    statistics.
    """
    from rdkit import DataStructs

    root = root or paths.DEV
    cases = list(csv.DictReader(open(root / 'round_cases.csv')))
    ligands = {r['case_id']: r for r in csv.DictReader(open(root / 'round_ligands.csv'))}
    receptors = {r['case_id']: r['cluster']
                 for r in csv.DictReader(open(root / 'round_receptors.csv'))}

    holdout = {r['case_id'] for r in cases if r['role'] == _RETIRED_TEST_ROLE}
    dev = [r['case_id'] for r in cases if r['role'] != _RETIRED_TEST_ROLE]

    by_cluster, by_smiles = defaultdict(list), defaultdict(list)
    for case in dev:
        by_cluster[receptors[case]].append(case)
        by_smiles[ligands[case]['smiles']].append(case)

    excluded: set[str] = set()
    for case in holdout:
        excluded.update(by_cluster[receptors[case]])
        excluded.update(by_smiles[ligands[case]['smiles']])

    dev_fps = [(case, _fingerprint(ligands[case]['smiles'])) for case in dev]
    dev_fps = [(case, fp) for case, fp in dev_fps if fp is not None]
    matrix_fps = [fp for _, fp in dev_fps]
    for case in holdout:
        fp = _fingerprint(ligands[case]['smiles'])
        if fp is None:
            continue
        for similarity, (dev_case, _) in zip(
                DataStructs.BulkTanimotoSimilarity(fp, matrix_fps), dev_fps):
            if similarity >= ANALOG:
                excluded.add(dev_case)
    excluded -= holdout

    roles = {case: 'retired_holdout' for case in holdout}
    for case in dev:
        if case in excluded:
            roles[case] = 'excluded_contamination'
            continue
        digest = hashlib.sha256(('expanded-v1|' + receptors[case]).encode()).hexdigest()
        value = int(digest[:12], 16) / 16 ** 12
        roles[case] = 'train' if value < TRAIN_FRACTION else 'val'

    info = dict(pool=len(cases), holdout=len(holdout), dev=len(dev),
                excluded=len(excluded),
                roles={role: sum(1 for v in roles.values() if v == role)
                       for role in ROLES})
    return roles, receptors, info


def case_rows(blk, roles: dict[str, str]) -> dict[str, np.ndarray]:
    """Row indices of each role in ``blk`` (cases absent from the tensor are skipped)."""
    return {role: np.array([blk.pos[c] for c in blk.ids if roles.get(c) == role])
            for role in ROLES}


def fit_rows(blk, roles: dict[str, str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(train_rows, val_rows, refit_rows)``; refit is train+val."""
    rows = case_rows(blk, roles)
    refit = np.concatenate([rows['train'], rows['val']])
    return rows['train'], rows['val'], refit


def write_split(path, blk, roles: dict[str, str], clusters: dict[str, str]) -> None:
    """Persist the split as ``case_id,role,cluster`` for audit."""
    with open(path, 'w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(['case_id', 'role', 'cluster'])
        for case in blk.ids:
            role = roles.get(case)
            if role is None:
                continue
            writer.writerow([case, role, clusters.get(case, '')])
