"""GNINA 1.3 CNN scoring, score-only.

GNINA is the strongest competitor in both benchmarks, so it must be re-runnable
rather than quoted: its numbers are the ones our claim is measured against.

Only ``--score_only`` is used — no docking, no minimisation, no search box, no
coordinate movement.  Each target is scored in one invocation whose ligand file
holds the frozen poses in frozen order; the parser then re-checks the record
names GNINA prints against that order, so a silent reordering surfaces as an
error rather than as a wrong ranking.

The binary is 1.2 GB and lives outside the repository
(``manuscript/current_round_analysis/module_F/bin/gnina.1.3``); the path is
overridable with ``POSE_RANKER_GNINA``.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

from . import paths as base_paths
from .. import paths as ranker_paths

GNINA_DEFAULT = (ranker_paths.ROOT
                 / 'manuscript/current_round_analysis/module_F/bin/gnina.1.3')

#: score-only, CNN rescoring, Vina scoring function, CPU, fixed seed
FLAGS = ['--score_only', '--cnn_scoring', 'rescore', '--scoring', 'vina',
         '--cpu', '2', '--no_gpu', '--seed', '0']

_NAME = re.compile(r'^##\s+([A-Za-z]\S*)\s+[-\d]')
_VALUE = {
    'gnina_vina': re.compile(r'^Affinity:\s+([-\d\.eE+]+)'),
    'cnn_score': re.compile(r'^CNNscore:\s+([-\d\.eE+]+)'),
    'cnn_affinity': re.compile(r'^CNNaffinity:\s+([-\d\.eE+]+)'),
    'cnn_variance': re.compile(r'^CNNvariance:\s+([-\d\.eE+]+)'),
}


def binary() -> Path:
    return Path(os.environ.get('POSE_RANKER_GNINA', GNINA_DEFAULT))


def available() -> tuple[bool, str]:
    path = binary()
    if not path.is_file():
        return False, f'GNINA binary missing: {path}'
    if not os.access(path, os.X_OK):
        return False, f'GNINA binary not executable: {path}'
    return True, 'ready'


def parse(stdout: str, expected_ids) -> tuple[list[dict], str]:
    """Per-pose scores in input order, plus a status string.

    GNINA prints each molecule's terms under a ``## <name>`` line *after* its
    numeric block, so names and values are collected independently and the name
    sequence is used as an ordering check rather than as the join key.
    """
    values = {k: [] for k in _VALUE}
    names = []
    for line in stdout.splitlines():
        match = _NAME.match(line)
        if match and match.group(1) != 'Name':
            names.append(match.group(1))
            continue
        for key, pattern in _VALUE.items():
            match = pattern.match(line)
            if match:
                values[key].append(float(match.group(1)))
                break

    n = len(expected_ids)
    counts = {k: len(v) for k, v in values.items()}
    if any(count != n for count in counts.values()):
        return [], f'parse_count_mismatch:{counts}'
    if names and names != list(expected_ids):
        return [], 'parse_name_order_mismatch'
    return [dict(pose_id=pose_id,
                 gnina_vina=values['gnina_vina'][i],
                 cnn_score=values['cnn_score'][i],
                 cnn_affinity=values['cnn_affinity'][i],
                 cnn_variance=values['cnn_variance'][i])
            for i, pose_id in enumerate(expected_ids)], 'OK'


def score_case(case: dict, out_dir: Path, timeout: int = 1800) -> str:
    """Score one case; a cached ``OK`` result short-circuits."""
    out_json = out_dir / f"{case['case_id']}.json"
    if out_json.is_file():
        try:
            if json.loads(out_json.read_text()).get('status') == 'OK':
                return 'cached'
        except ValueError:
            pass
        out_json.unlink()

    ready, why = available()
    if not ready:
        raise RuntimeError(f'GNINA cannot be re-run: {why}')

    env = dict(os.environ)
    env.update({'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
                'OPENBLAS_NUM_THREADS': '2', 'CUDA_VISIBLE_DEVICES': ''})
    command = [str(binary()), '-r', str(case['receptor_pdbqt']),
               '-l', str(case['ligands'])] + FLAGS
    completed = subprocess.run(command, capture_output=True, text=True, env=env,
                               timeout=timeout)
    rows, status = parse(completed.stdout, case['pose_ids'])
    out_json.write_text(json.dumps(dict(case_id=case['case_id'], status=status,
                                        poses=rows), indent=1))
    return 'OK' if status == 'OK' else 'FAILED'


def score_cohort(cohort: str = 'casf_l2', workers: int = 8,
                 limit: int | None = None) -> dict:
    """Score every case of a cohort in parallel."""
    from concurrent.futures import ThreadPoolExecutor

    ready, why = available()
    if not ready:
        raise RuntimeError(f'GNINA cannot be re-run: {why}')
    if cohort == 'casf_l2':
        from . import casf_inputs
        cases = casf_inputs.load('casf_l2')['cases']
    else:
        from .. import paths as ranker_paths
        cases = json.loads(
            (ranker_paths.E2 / 'eval_e2' / 'inputs.json').read_text())['cases']
    cases = cases[:limit or None]

    out_dir = base_paths.cache_family(cohort, 'gnina')
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {'OK': 0, 'cached': 0, 'FAILED': 0}
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(score_case, case, out_dir): case['case_id']
                   for case in cases}
        for index, (future, case_id) in enumerate(futures.items(), 1):
            try:
                state = future.result()
            except Exception as exc:            # noqa: BLE001 - collect
                state = 'FAILED'
                failures.append((case_id, f'{type(exc).__name__}: {exc}'))
            counts[state] = counts.get(state, 0) + 1
            if index % 25 == 0:
                print(f'gnina {index}/{len(cases)} {counts}', flush=True)
    print(json.dumps(dict(cohort=cohort, **counts, failures=failures[:5]), indent=1))
    return dict(cohort=cohort, **counts, failures=failures)
