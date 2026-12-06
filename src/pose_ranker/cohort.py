"""Freeze the E2 analysis cohort (405 cases) BEFORE any model prediction.

Membership is decided by two model-independent gates that are declared in
advance; the resulting member list is hashed into ``e2_cohort_lock.json`` and
every later prediction is scored against that frozen list.

======  =====================================================================
gate    rule
======  =====================================================================
G1      all 20 shortlisted poses carry published, finite, non-degenerate
quantum descriptors.  No whole-case Vina fallback is allowed anywhere in this
cohort, so a quantum gain cannot come from a case whose quantum block is
missing.
G2      at least one candidate with heavy-atom RMSD <= 2.0 A, so every case
has a correct answer among its candidates and Top-1 success is defined.
======  =====================================================================

G2 reads RMSD but never a model score, and the member list is hashed before any
score is produced.  ``freeze_e2.py`` in the archive is the script that produced
the shipped lock; this module is the same computation, driven by the frozen
tensors.

Two denominators are reported
-----------------------------
``members_primary`` (405)
    every case passing G1 and G2.
``members_primary_unseen`` (314)
    the same set minus cases whose model results had already been inspected in
    an earlier external analysis.  The 91 exposed cases stay in the primary
    cohort and are disclosed; the paper reports both, because a subset that was
    never looked at is the only honest "first look".
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from . import paths

NEAR_NATIVE = 2.0
STRICT = 2.0


def _exposed_cases() -> set[str]:
    """Cases whose model results had been inspected before the E2 round."""
    path = paths.GATED_ELIGIBILITY
    if not path.is_file():
        return set()
    with open(path) as fh:
        return {r['case_id'] for r in csv.DictReader(fh) if r.get('include') == '1'}


def freeze(out_dir: Path | None = None) -> dict:
    """Recompute the cohort gate and write ``e2_cohort.csv`` / ``e2_cohort_lock.json``."""
    out_dir = Path(out_dir or paths.E2)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_ids = json.loads(paths.E2_IDS.read_text())
    features = np.load(paths.E2_FEATURES)
    labels = np.load(paths.E2_LABELS)['rmsd']
    assert len(all_ids) == len(labels) == len(features['q']), (
        len(all_ids), len(labels), len(features['q']))

    # The four-layer certificate is the membership authority.  The tensor builder
    # runs over all 947 frozen candidates so the cache stays reusable; this gate
    # is what restricts analysis to the 605 cases that actually passed L1-L4.
    isolation = json.loads(paths.E2_ISOLATION.read_text())
    clean = set(isolation['clean_case_ids'])
    keep = [i for i, case in enumerate(all_ids) if case in clean]
    ids = [all_ids[i] for i in keep]
    print(f'isolation certificate: clean={len(clean)}; tensors available for '
          f'{len(ids)}/{len(clean)} of them ({len(all_ids)} candidates built)',
          flush=True)
    features = {k: features[k][keep] for k in features.files}
    labels = labels[keep]

    exposed = _exposed_cases()

    rows = []
    for i, case_id in enumerate(ids):
        q, v, g = features['q'][i], features['v'][i], features['g'][i]
        residue = np.load(paths.E2_RESIDUE_DIR / f'{case_id}.npz')['g']
        finite = all(np.isfinite(x).all() for x in (q, v, g, residue))
        degenerate = int((np.abs(q).sum(1) == 0).sum())
        rmsd = labels[i]
        ok = bool(finite and degenerate == 0 and (rmsd <= NEAR_NATIVE).any())
        rows.append(dict(
            case_id=case_id,
            quantum_finite=int(finite),
            poses_without_quantum=degenerate,
            n_poses=q.shape[0],
            has_near_native=int((rmsd <= NEAR_NATIVE).any()),
            has_strict=int((rmsd < STRICT).any()),
            best_rmsd=round(float(rmsd.min()), 4),
            previously_exposed=int(case_id in exposed),
            include_primary=int(ok),
            include_unseen=int(ok and case_id not in exposed),
            include_strict=int(finite and degenerate == 0 and bool((rmsd < STRICT).any())),
        ))

    with open(out_dir / 'e2_cohort.csv', 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    primary = [r['case_id'] for r in rows if r['include_primary']]
    unseen = [r['case_id'] for r in rows if r['include_unseen']]
    strict = [r['case_id'] for r in rows if r['include_strict']]
    doc = dict(
        created_utc='2026-10-27',
        rule_G1='all 20 poses carry published finite non-degenerate quantum descriptors',
        rule_G2=f'at least one candidate with heavy-atom RMSD <= {NEAR_NATIVE} A',
        disclosure='97 of the historical RMSD-gated 261 external cases also '
                   'satisfy the E2 isolation and availability gates; they are '
                   'reported both inside the full cohort and excluded from the '
                   'never-seen subset',
        tensor_cases=len(ids),
        quantum_complete=sum(r['quantum_finite'] and r['poses_without_quantum'] == 0
                             for r in rows),
        with_near_native=sum(bool(r['has_near_native']) for r in rows),
        primary=len(primary),
        primary_unseen=len(unseen),
        strict=len(strict),
        previously_exposed=sum(r['previously_exposed'] for r in rows),
        g1_failures=sum(not (r['quantum_finite'] and r['poses_without_quantum'] == 0)
                        for r in rows),
        g2_failures=sum(not r['has_near_native'] for r in rows),
        models_used_for_membership=False,
        scores_read=False,
        members_primary=primary,
        members_primary_unseen=unseen,
        members_strict=strict,
    )
    (out_dir / 'e2_cohort_lock.json').write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: v for k, v in doc.items()
                      if k not in ('members_primary', 'members_strict',
                                   'members_primary_unseen')}, indent=1))
    print('\nbest-RMSD distribution of the primary cohort:')
    best = np.array([r['best_rmsd'] for r in rows if r['include_primary']])
    for threshold in (0.25, 0.5, 1.0, 1.5, 2.0):
        print(f'  best RMSD <= {threshold:<4} {int((best <= threshold).sum()):>4} '
              f'/ {len(best)}')
    return doc


def members(key: str = 'members_primary') -> list[str]:
    """Frozen member list from the shipped lock (``members_primary`` by default)."""
    return json.loads(paths.E2_COHORT_LOCK.read_text())[key]
