#!/usr/bin/env python3
"""Verify every integrity claim of the release.

Checks:

1. every file in ``MANIFEST.sha256`` exists and matches its SHA-256;
2. ``evidence/FINAL_20261028/MANIFEST.sha256`` verifies inside its own directory;
3. every ``prediction_lock.json`` matches its ``predictions.json`` and says
   ``labels_read: false``;
4. the E2 cohort lock contains 405 primary and 314 never-seen members;
5. E2 tensors have 579 x 20 rows and the documented block widths;
6. the CASF label pools cover 285 targets and 22,777 pose-level RMSD values;
7. baseline caches have the expected per-family file counts.

Exit status 0 only when every check passes.

    python scripts/verify_release.py [--root PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

E2_MEMBERS = 405
E2_UNSEEN = 314
E2_CASES = 579
E2_POSES = 20
CASF_TARGETS = 285
CASF_LABELS = 22777
BASELINE_COUNTS = {
    'e2_405/gnina': 405, 'e2_405/igmodel': 405, 'e2_405/deeprmsd': 405,
    'e2_405/genscore': 405, 'e2_405/rtm': 405, 'e2_405/pignet': 405,
    'casf_l2/gnina': 285, 'casf_l2/igmodel': 285, 'casf_l2/deeprmsd': 285,
}
LOCK_DIRS = ('data/e2/eval_e2', 'data/e2/eval_e2_slim',
             'data/e2/eval_casf', 'data/e2/eval_casf_slim')


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 22), b''):
            digest.update(block)
    return digest.hexdigest()


class Report:
    def __init__(self) -> None:
        self.failed = 0

    def ok(self, label: str, detail: str = '') -> None:
        print(f'PASS  {label}{("  " + detail) if detail else ""}')

    def fail(self, label: str, detail: str) -> None:
        print(f'FAIL  {label}  {detail}')
        self.failed += 1


def check_manifest(root: Path, report: Report) -> None:
    manifest = root / 'MANIFEST.sha256'
    if not manifest.is_file():
        report.fail('manifest', 'MANIFEST.sha256 missing')
        return
    missing, bad, count = [], [], 0
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        expected, _, rel = line.partition('  ')
        path = root / rel
        count += 1
        if not path.is_file():
            missing.append(rel)
        elif sha256(path) != expected:
            bad.append(rel)
    if missing or bad:
        report.fail('manifest', f'{count} files, missing={missing[:5]}, changed={bad[:5]}')
    else:
        report.ok('manifest', f'{count} files')


def check_evidence(root: Path, report: Report) -> None:
    archive = root / 'evidence/FINAL_20261028'
    manifest = archive / 'MANIFEST.sha256'
    if not manifest.is_file():
        report.fail('evidence manifest', 'not found')
        return
    result = subprocess.run(['sha256sum', '-c', '--quiet', 'MANIFEST.sha256'],
                            cwd=archive, capture_output=True, text=True)
    if result.returncode == 0:
        report.ok('evidence manifest', f'{len(manifest.read_text().splitlines())} files')
    else:
        report.fail('evidence manifest', result.stdout.strip() or result.stderr.strip())


def check_locks(root: Path, report: Report) -> None:
    bad = []
    for rel in LOCK_DIRS:
        directory = root / rel
        lock = json.loads((directory / 'prediction_lock.json').read_text())
        actual = sha256(directory / 'predictions.json')
        if actual != lock['predictions_sha256']:
            bad.append(f'{rel}: hash mismatch')
        if lock['labels_read'] is not False:
            bad.append(f'{rel}: labels_read is not false')
    if bad:
        report.fail('prediction locks', '; '.join(bad))
    else:
        report.ok('prediction locks', f'{len(LOCK_DIRS)} directories')


def check_cohort(root: Path, report: Report) -> None:
    lock = json.loads((root / 'data/e2/e2_cohort_lock.json').read_text())
    primary = lock.get('members_primary', [])
    unseen = lock.get('members_primary_unseen', [])
    if (len(primary), len(unseen)) != (E2_MEMBERS, E2_UNSEEN):
        report.fail('cohort lock', f'{len(primary)}/{len(unseen)}, expected '
                                   f'{E2_MEMBERS}/{E2_UNSEEN}')
        return
    if lock.get('scores_read') is not False:
        report.fail('cohort lock', 'scores_read is not false')
        return
    report.ok('cohort lock', f'{E2_MEMBERS} primary / {E2_UNSEEN} unseen')


def check_tensors(root: Path, report: Report) -> None:
    features = np.load(root / 'data/e2/e2_features.npz')
    residue = np.load(root / 'data/e2/e2_residue_g.npz')
    labels = np.load(root / 'data/e2/e2_labels.npz')
    shapes = {
        'v': features['v'].shape, 'q': features['q'].shape,
        'g': features['g'].shape, 'b': features['b'].shape,
        'res': residue['g'].shape, 'rmsd': labels['rmsd'].shape,
    }
    expected = {
        'v': (E2_CASES, E2_POSES, 5), 'q': (E2_CASES, E2_POSES, 27),
        'g': (E2_CASES, E2_POSES, 338), 'b': (E2_CASES, E2_POSES),
        'res': (E2_CASES, E2_POSES, 1470), 'rmsd': (E2_CASES, E2_POSES),
    }
    if shapes != expected:
        report.fail('E2 tensors', f'{shapes}')
        return
    if not np.isfinite(features['q']).all():
        report.fail('E2 tensors', 'non-finite quantum values')
        return
    report.ok('E2 tensors', f'{E2_CASES} x {E2_POSES}')


def check_casf(root: Path, report: Report) -> None:
    meta = json.loads((root / 'data/quantum_evidence/casf_metadata.json').read_text())
    ids = [row['case_id'] for row in meta if row['condition'] == 'L2']
    if len(ids) != CASF_TARGETS:
        report.fail('CASF metadata', f'{len(ids)} L2 targets, expected {CASF_TARGETS}')
        return
    total = 0
    for case in ids:
        pool = json.loads((root / f'data/casf/pools/{case}.json').read_text())
        total += len(pool['candidates'])
    if total != CASF_LABELS:
        report.fail('CASF pools', f'{total} pose labels, expected {CASF_LABELS}')
        return
    report.ok('CASF pools', f'{CASF_TARGETS} targets / {CASF_LABELS} labels')


def check_baselines(root: Path, report: Report) -> None:
    bad = []
    for rel, expected in BASELINE_COUNTS.items():
        found = len(list((root / 'data/baselines' / rel).glob('*.json')))
        if found != expected:
            bad.append(f'{rel}: {found} != {expected}')
    if bad:
        report.fail('baseline caches', '; '.join(bad))
    else:
        report.ok('baseline caches', f'{len(BASELINE_COUNTS)} families')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path,
                        default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    root = args.root.resolve()

    report = Report()
    check_manifest(root, report)
    check_evidence(root, report)
    check_locks(root, report)
    check_cohort(root, report)
    check_tensors(root, report)
    check_casf(root, report)
    check_baselines(root, report)

    print()
    if report.failed:
        print(f'{report.failed} CHECK(S) FAILED')
        return 1
    print('ALL CHECKS PASSED')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
