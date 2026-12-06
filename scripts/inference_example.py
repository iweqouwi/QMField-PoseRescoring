#!/usr/bin/env python3
"""Rank one E2 case with a delivered model and compare with the archived prediction.

    python scripts/inference_example.py --case v3_mine_3p3z_3p3z_lig
    python scripts/inference_example.py --case v3_mine_3p3z_3p3z_lig --model VQ_L3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from pose_ranker import paths, score  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', default='v3_mine_3p3z_3p3z_lig')
    parser.add_argument('--model', choices=('VG2QI', 'VQ_L3'), default='VG2QI')
    args = parser.parse_args(argv)

    case = args.case
    arrays = np.load(paths.E2 / '_vqgb' / f'{case}.npz')
    pose_ids = [str(p) for p in arrays['pose_ids']]
    ranking = score.rank_case(
        args.model, v=arrays['v'], q=arrays['q'], g=arrays['g'],
        res=np.load(paths.E2 / '_residue' / f'{case}.npz')['g'], b=arrays['b'])
    best = int(np.argmax(ranking))

    print(f'case          {case}   ({len(pose_ids)} candidates)')
    print(f'model         {args.model}')
    print(f'top-1 pose    {pose_ids[best]:<20} score = {ranking[best]:.6f}')

    eval_dir = paths.E2_OUT if args.model == 'VG2QI' else paths.E2_SLIM_OUT
    doc = json.loads((eval_dir / 'predictions.json').read_text())
    if case in doc['members']:
        index = doc['members'].index(case)
        archived = np.asarray(doc['scores'][args.model][index], float)
        order_new = np.argsort(-np.asarray(ranking, float), kind='stable')
        order_old = np.argsort(-archived, kind='stable')
        print(f'archived      {pose_ids[int(np.argmax(archived))]:<20} '
              f'score = {archived.max():.6f}')
        print(f'identical ordering: {"yes" if np.array_equal(order_new, order_old) else "NO"}'
              f'   max |Δscore| = {np.abs(np.asarray(ranking) - archived).max():.3e}')
    else:
        print(f'{case} is not in the E2 cohort; no archived prediction to compare')

    labels = np.load(paths.E2_LABELS)['rmsd']
    ids = json.loads(paths.E2_IDS.read_text())
    if case in ids:
        rmsd = labels[ids.index(case)]
        print(f'heavy-atom RMSD of top-1: {rmsd[best]:.2f} A  '
              f'(near-native: {"yes" if rmsd[best] <= 2.0 else "no"})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
