"""DeepRMSD + Vina scorer — the baseline whose model had to be re-obtained.

DeepRMSD (Wang et al.) is a CNN over residue x atom-type contact features that
predicts a pose's RMSD to the native structure; the published "DeepRMSD+Vina"
*scoring* half combines it with Vina's intermolecular energy 50/50:

    combined = 0.5 * pred_rmsd + 0.5 * inter_vina        (lower is better)

Status
------
The original adapter, its dependency stack and the ``atomtype_mapping.json`` were
lost with the retired ``comparison_20261025`` round, which is why this baseline
was **absent from E2 for one round**.  It is now restored from the upstream
repository (``zchwang/DeepRMSD-Vina_Optimization``, checkpoint
``models/bestmodel_cpu.pth``) and re-run here, so the E2 table again covers every
public baseline the project has ever compared against.

Two details that would silently change the numbers
--------------------------------------------------
**Ligand input must carry an AutoDock torsion tree.**  DeepRMSD's parser walks
``ROOT`` / ``BRANCH`` blocks and derives heavy-atom indices from the atom
numbering, so an SDF or a naive PDBQT is not accepted.  :func:`write_case_pdbqt`
therefore rebuilds a PDBQT per pose with Meeko — the same tool that produced the
pool's own ``ligand.pdbqt`` — inside one multi-``MODEL`` file, and records the
MODEL index -> pose id mapping so scores can be joined unambiguously.

**The checkpoint predates PyTorch 2.6.**  ``torch.load`` now defaults to
``weights_only=True`` and refuses this file; the loader is called with
``weights_only=False`` through the environment variable that the upstream script
honours, rather than by editing third-party source.

Why the score is re-oriented
----------------------------
``combined`` is lower-is-better.  :mod:`pose_ranker.baselines.registry` declares
that direction once, so this module stores the raw values and the loader flips
them.  Storing pre-flipped numbers is how sign bugs spread.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

from . import paths as base_paths

#: upstream checkout; override with ``POSE_RANKER_DEEPRMSD``.  It is *not*
#: shipped (third-party code); clone it next to the repository or point the
#: variable at an existing checkout.
DEEPRMSD_DEFAULT = (base_paths.ROOT / 'external'
                    / 'DeepRMSD-Vina_Optimization-master')

MEAN_STD_NAME = 'r6-r1_0.3-2.0nm_train_mean_std.csv'
CHECKPOINT_NAME = 'bestmodel_cpu.pth'


def _root(root: Path | None = None) -> Path:
    root = Path(root or os.environ.get('POSE_RANKER_DEEPRMSD', DEEPRMSD_DEFAULT))
    if not (root / 'scoring/scripts/run.py').is_file():
        raise FileNotFoundError(
            f'DeepRMSD checkout not found at {root}. '
            f'Set POSE_RANKER_DEEPRMSD to the upstream repository root '
            f'(needs scoring/scripts/run.py and models/{CHECKPOINT_NAME}).')
    return root


# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #
def write_case_pdbqt(poses_sdf: Path, out_pdbqt: Path) -> list[str]:
    """Convert one case's pose SDF into a multi-MODEL PDBQT with torsion trees.

    Returns the pose names in file order, which is the order DeepRMSD reports.
    """
    warnings.filterwarnings('ignore')
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')

    supplier = Chem.SDMolSupplier(str(poses_sdf), removeHs=False, sanitize=True)
    names, blocks = [], []
    for index, mol in enumerate(supplier, 1):
        if mol is None:
            raise ValueError(f'unreadable molecule {index} in {poses_sdf}')
        name = mol.GetProp('_Name') if mol.HasProp('_Name') else f'pose{index}'
        setups = MoleculePreparation().prepare(mol)
        if not setups:
            raise ValueError(f'Meeko produced no setup for {name} in {poses_sdf}')
        text, ok, error = PDBQTWriterLegacy.write_string(setups[0])
        if not ok:
            raise ValueError(f'Meeko failed for {name} in {poses_sdf}: {error}')
        keep = ('ATOM', 'HETATM', 'ROOT', 'ENDROOT', 'BRANCH', 'ENDBRANCH',
                'TORSDOF')
        blocks.append([line for line in text.splitlines()
                       if line.startswith(keep)])
        names.append(name)

    out_pdbqt.parent.mkdir(parents=True, exist_ok=True)
    with out_pdbqt.open('w') as handle:
        for index, body in enumerate(blocks, 1):
            handle.write(f'MODEL {index}\n')
            handle.write('\n'.join(body) + '\n')
            handle.write('ENDMDL\n')
    return names


def inputs_for(cohort: str = 'e2_405', out_dir: Path | None = None) -> dict:
    """Build (or reuse) the DeepRMSD input bundle for a cohort.

    Two cohorts are supported and they source their inputs differently:

    ``e2_405``
        the per-case receptor PDBQT + pose SDF that every E2 baseline used
        (``eval_e2/inputs.json``), built from the prepared pool.
    ``casf_l2``
        the official CASF coreset receptor and the frozen 20-pose candidate set
        (:mod:`pose_ranker.baselines.casf_inputs`).

    Either way every method in the table scores the identical poses of the
    identical complexes, so the comparison stays paired.
    """
    if cohort == 'casf_l2':
        return _inputs_casf(out_dir)

    from .. import paths as ranker_paths
    return _inputs_from_manifest(
        json.loads((ranker_paths.E2 / 'eval_e2' / 'inputs.json').read_text()),
        cohort, out_dir,
        default_dir=ranker_paths.E2 / 'eval_e2' / 'deeprmsd_inputs')


def _inputs_from_manifest(manifest: dict, cohort: str, out_dir: Path | None,
                          default_dir: Path) -> dict:
    from .. import paths as ranker_paths
    out_dir = Path(out_dir or base_paths.cache_family(cohort, 'deeprmsd_inputs')
                   or default_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return _write_bundle(manifest['cases'], cohort, out_dir)


def _inputs_casf(out_dir: Path | None) -> dict:
    from . import casf_inputs
    bundle = casf_inputs.load('casf_l2')
    out_dir = Path(out_dir or base_paths.cache_family('casf_l2', 'deeprmsd_inputs')
                   or base_paths.COHORT_ROOT['casf_l2'] / 'deeprmsd_inputs')
    out_dir.mkdir(parents=True, exist_ok=True)
    usable = [c for c in bundle['cases'] if c.get('receptor_pdbqt')]
    return _write_bundle(usable, 'casf_l2', out_dir)


def _write_bundle(cases: list[dict], cohort: str, out_dir: Path) -> dict:
    """Convert each case's poses to a torsion-tree PDBQT and index the result."""
    built, skipped = [], []
    for case in cases:
        case_id = case['case_id']
        poses_sdf = Path(case['ligands'])
        receptor = Path(case['receptor_pdbqt'])
        if not poses_sdf.is_file() or not receptor.is_file():
            skipped.append((case_id, 'input missing'))
            continue
        target = out_dir / f'{case_id}.pdbqt'
        mapping = out_dir / f'{case_id}.json'
        if not target.is_file() or not mapping.is_file():
            try:
                names = write_case_pdbqt(poses_sdf, target)
            except (ValueError, OSError) as exc:
                skipped.append((case_id, f'{type(exc).__name__}: {exc}'))
                continue
            mapping.write_text(json.dumps(dict(
                case_id=case_id, model_to_pose=names,
                pose_to_model={name: i for i, name in enumerate(names, 1)},
                receptor=str(receptor), source_sdf=str(poses_sdf)), indent=1))
        built.append(dict(case_id=case_id, pdbqt=str(target), receptor=str(receptor),
                          mapping=str(mapping)))
    doc = dict(cohort=cohort, cases=built, skipped=skipped)
    (out_dir / 'inputs.json').write_text(json.dumps(doc, indent=1))
    print(f'deeprmsd inputs [{cohort}]: built={len(built)} skipped={len(skipped)}')
    for case_id, why in skipped[:5]:
        print(f'  SKIP {case_id}: {why}')
    return doc


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
def score_case(root: Path, case: dict, out_json: Path, threads: int = 2) -> str:
    """Score one case; write ``{case_id, status, scores{...}, poses[...]}``.

    A cached ``FAILED`` record is retried rather than trusted: the usual cause is
    a missing AD4 atom type in the vendored mapping table, which is fixable
    without touching the poses.
    """
    if out_json.is_file():
        try:
            cached = json.loads(out_json.read_text())
        except ValueError:
            cached = {}
        if cached.get('status') == 'OK':
            return 'cached'
        out_json.unlink()
    cmd = [sys.executable, str(root / 'scoring/scripts/run.py'),
           '-target', case['case_id'].split('_')[2] if '_' in case['case_id'] else 'case',
           '-pose_fpath', case['pdbqt'], '-rec_fpath', case['receptor'],
           '-mean_std_file', str(root / 'models' / MEAN_STD_NAME),
           '-model', str(root / 'models' / CHECKPOINT_NAME),
           '-out_fpath', str(out_json.with_suffix('.csv'))]
    env = dict(os.environ)
    env['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'      # checkpoint predates torch 2.6
    env['OMP_NUM_THREADS'] = str(threads)
    env['MKL_NUM_THREADS'] = str(threads)
    env['CUDA_VISIBLE_DEVICES'] = ''
    completed = subprocess.run(cmd, capture_output=True, text=True, env=env,
                               cwd=str(root / 'scoring/scripts'), timeout=3600)
    csv_path = out_json.with_suffix('.csv')
    if completed.returncode != 0 or not csv_path.is_file():
        out_json.write_text(json.dumps(dict(
            case_id=case['case_id'], status='FAILED',
            stderr=completed.stderr[-2000:]), indent=1))
        return 'FAILED'

    mapping = json.loads(Path(case['mapping']).read_text())['model_to_pose']
    rows = []
    with csv_path.open() as handle:
        header = handle.readline().strip().split(',')
        for line in handle:
            parts = line.strip().split(',')
            if len(parts) != len(header):
                continue
            label, values = parts[0], dict(zip(header[1:], parts[1:]))
            index = int(label.rsplit('-', 1)[-1]) - 1        # "<basename>-<n>"
            if not 0 <= index < len(mapping):
                continue
            rows.append(dict(pose_id=mapping[index],
                             pred_rmsd=float(values['pred_rmsd']),
                             inter_vina=float(values['inter_vina']),
                             combined=float(values['rmsd_vina'])))
    payload = dict(case_id=case['case_id'], status='OK', pose_ids=[r['pose_id'] for r in rows],
                   scores={key: [r[key] for r in rows]
                           for key in ('combined', 'pred_rmsd', 'inter_vina')},
                   poses=rows)
    out_json.write_text(json.dumps(payload))
    csv_path.unlink(missing_ok=True)
    return 'OK'


def score_cohort(cohort: str = 'e2_405', workers: int = 8,
                 root: Path | None = None, limit: int | None = None) -> dict:
    """Score every case of a cohort in parallel and write one JSON per case."""
    from concurrent.futures import ProcessPoolExecutor

    root = _root(root)
    inputs = inputs_for(cohort)
    out_dir = base_paths.cache_family(cohort, 'deeprmsd')
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(root, case, out_dir / f"{case['case_id']}.json")
            for case in inputs['cases']][:limit or None]
    results = {'OK': 0, 'cached': 0, 'FAILED': 0}
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(score_case, *job): job[1]['case_id'] for job in jobs}
        for index, (future, case_id) in enumerate(futures.items(), 1):
            try:
                state = future.result()
            except Exception as exc:                       # noqa: BLE001 - collect
                state = 'FAILED'
                failures.append((case_id, f'{type(exc).__name__}: {exc}'))
            results[state] = results.get(state, 0) + 1
            if state == 'FAILED':
                failures.append((case_id, 'see per-case json'))
            if index % 25 == 0:
                print(f'deeprmsd {index}/{len(jobs)} {results}', flush=True)
    print(json.dumps(dict(cohort=cohort, **results, failures=failures[:5]), indent=1))
    return dict(cohort=cohort, **results, failures=failures)


def top1_hits(cohort: str = 'e2_405') -> dict[str, dict[str, float]]:
    """Raw per-pose scores, for the loader (not oriented)."""
    out_dir = base_paths.cache_family(cohort, 'deeprmsd')
    result = {}
    if out_dir is None or not out_dir.is_dir():
        return result
    for path in sorted(out_dir.glob('*.json')):
        try:
            payload = json.loads(path.read_text())
        except ValueError:
            continue
        if payload.get('status') != 'OK':
            continue
        result[payload['case_id']] = dict(zip(payload['pose_ids'],
                                              payload['scores']['combined']))
    return result
