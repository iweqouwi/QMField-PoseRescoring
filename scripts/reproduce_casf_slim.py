#!/usr/bin/env python3
"""Recompute the compact-arm CASF-2016 L2 table from the two frozen prediction files.

The archived ``eval_casf_slim/metrics.json`` was produced by a small script that is
not part of the internal tree any more.  This module reproduces it exactly:

* ``VQ_L3`` and ``Vina`` come from ``data/e2/eval_casf_slim/predictions.json``;
* ``VG2QI``, ``VG2Q``, ``VG2`` and ``VG`` come from the frozen full-model
  ``data/e2/eval_casf/predictions.json`` (they are the reference arms);
* labels are the official RMSD pools, read after both prediction locks verify.

Run from the repository root:

    python scripts/reproduce_casf_slim.py [--check]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from pose_ranker import casf, paths, stats  # noqa: E402

THRESHOLD = 2.0
SLIM_ARMS = ('VQ_L3', 'Vina')
REFERENCE_ARMS = ('VG2QI', 'VG2Q', 'VG2', 'VG')
CONTRASTS = (('VQ_L3', 'Vina'), ('VQ_L3', 'VG2QI'), ('VQ_L3', 'VG2Q'),
             ('VQ_L3', 'VG2'), ('VQ_L3', 'VG'))


def _load(path: Path) -> dict:
    lock = json.loads((path.parent / 'prediction_lock.json').read_text())
    assert casf._sha(path) == lock['predictions_sha256'], \
        f'{path} does not match its lock'
    assert lock['labels_read'] is False, 'lock claims labels were already read'
    return json.loads(path.read_bytes())


def recompute() -> dict:
    slim = _load(paths.E2 / 'eval_casf_slim' / 'predictions.json')
    full = _load(paths.CASF_OUT / 'predictions.json')
    rmsd, folds, ids = casf.official_labels()
    groups = [folds[c] for c in ids]

    arms: dict[str, list] = {}
    for name in SLIM_ARMS:
        arms[name] = slim['arms'][name]
    for name in REFERENCE_ARMS:
        arms[name] = full['arms'][name]

    metrics, hits = {}, {}
    for name, rows in arms.items():
        by_case = {r['case_id']: r for r in rows}
        hit, strict, top3 = [], [], []
        for case in ids:
            row = by_case[case]
            score = np.asarray(row['scores'], float)
            label = np.asarray([rmsd[case][p] for p in row['poses']], float)
            order = np.argsort(-score, kind='stable')
            hit.append(int(label[order[0]] <= THRESHOLD))
            strict.append(int(label[order[0]] < THRESHOLD))
            top3.append(int((label[order[:3]] <= THRESHOLD).any()))
        hits[name] = np.asarray(hit)
        metrics[name] = dict(
            top1=int(hits[name].sum()), pct=round(100 * float(hits[name].mean()), 2),
            strict_top1=int(sum(strict)), top3=int(sum(top3)),
            macro=round(stats.macro_by_group(hits[name], groups), 2),
            fallbacks=int(sum(by_case[c]['fallback'] for c in ids)))

    contrasts = {}
    for a, b in CONTRASTS:
        contrasts[f'{a} - {b}'] = casf._paired(hits[a], hits[b], groups)

    lock = json.loads((paths.E2 / 'eval_casf_slim' / 'prediction_lock.json').read_text())
    return dict(n=len(ids), clusters=len(set(groups)), metrics=metrics,
                contrasts=contrasts, fallbacks=metrics['VQ_L3']['fallbacks'],
                prediction_lock_sha256=lock['predictions_sha256'],
                labels_read_after_lock=True, no_crystal_in_pool=True,
                reference_arms='VG2QI/VG2Q/VG2/VG read from the frozen '
                               'eval_casf/predictions.json')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true',
                        help='compare with the shipped metrics.json, do not write')
    args = parser.parse_args(argv)

    out = paths.E2 / 'eval_casf_slim' / 'metrics.json'
    result = recompute()
    blob = json.dumps(result, indent=1)
    if args.check:
        same = out.is_file() and out.read_text() == blob
        print(f'{"identical" if same else "DIFFERS"}: {out}')
        return 0 if same else 1
    out.write_text(blob)
    print(f'wrote {out}')
    print(json.dumps(result['metrics'], indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
