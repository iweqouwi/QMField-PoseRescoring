"""CASF-2016 docking-power L2 — the public benchmark half of the evaluation.

Two benchmarks are reported and they answer different questions:

``E2 405`` (:mod:`pose_ranker.evaluate`)
    Generalisation to complexes no baseline has seen.  Isolated by four layers,
    self-built, so the numbers are honest but not comparable to a paper.
``CASF L2 285`` (this module)
    The community's own docking-power set.  Every published method reports it,
    so it is the only place our numbers can be put side by side with theirs —
    and the only place a reader can check the claim without trusting our splits.

Frozen protocol
---------------
``candidate set``
    Official CASF decoys, reduced to a Vina top-20 internal cascade.  No crystal
    conformation in the pool.
``denominator``
    Fixed at 285.  A target that fails is counted as a miss, never dropped.
``fallback``
    Whole-case Vina when any pose of the case lacks valid quantum features.  A
    partial quantum block is never mixed with a full one.
``labels``
    Read only after every arm's predictions are written and hashed.

What can still be recomputed, and what cannot
---------------------------------------------
``evaluate``
    Always works.  It reads the locked predictions, the official RMSD pools and
    the 285-protein folds — no features, no GPU.
``score``
    Needs the per-target feature archive ``quantum_evidence/casf_features.npz``
    (present) **and** the 1,470-d residue contact moments, whose archive
    (``comparison_20261025/casf_transfer/features.npz``) was lost with a retired
    round.  Arms that consume the residue block (``VG2*``, ``VQ_L*``) therefore
    cannot be re-scored from scratch, and :func:`score` says so instead of
    silently producing a different table.  The ``V``/``VQ``/``VG``/``VGQ`` arms
    can be re-scored, which is exactly what the quantum-vs-geometry question
    needs.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import features, paths, stats

THRESHOLD = 2.0
DENOMINATOR = 285

#: arms whose blocks are fully available without the lost residue archive
SCORABLE_ARMS = ('V', 'VQ', 'VG', 'VGQ')
#: arms that need the 1,470-d residue moments
RESIDUE_ARMS = ('VR', 'VRQ', 'VG2', 'VG2Q', 'VG2Q_shuffle', 'VG2Q_zero', 'VG2QI')
#: delivered slim arms, all of which need the residue block at some level
SLIM_RESIDUE_ARMS = tuple(features.SLIM_ARMS)

#: the archive's evidence file predates the registry's current labels, so an old
#: name has to be resolved before "is this method live?" can be answered.
FROZEN_ALIASES = {'GNINA CNNscore': 'gnina'}

#: the quantum-increment pairs that matter on CASF
CONTRASTS = [('VQ', 'V'), ('VGQ', 'VG'), ('VG2Q', 'VG2'),
             ('VG2QI', 'VG2'), ('VG2QI', 'VG2Q'), ('VG2QI', 'Vina'),
             ('VG2Q', 'Vina'), ('VG2Q', 'VG2')]


def _sha(path: Path) -> str:
    return features.sha(path)


def _lock(out_dir: Path) -> tuple[dict, dict]:
    lock = json.loads((out_dir / 'prediction_lock.json').read_text())
    assert _sha(out_dir / 'predictions.json') == lock['predictions_sha256'], \
        'CASF predictions do not match their lock — refusing to score'
    assert lock['labels_read'] is False, 'lock claims labels were already read'
    return lock, json.loads((out_dir / 'predictions.json').read_bytes())


def official_labels() -> tuple[dict[str, dict[str, float]], dict[str, str], list[str]]:
    """``(rmsd, cluster, target_ids)`` for the 285 L2 targets, from the locked pools."""
    meta = json.loads((paths.QUANTUM_EVIDENCE / 'casf_metadata.json').read_text())
    rmsd: dict[str, dict[str, float]] = {}
    for row in meta:
        pool = json.loads((paths.CASF_POOLS / f"{row['case_id']}.json").read_text())
        rmsd[row['case_id']] = {p['pose_id']: float(p['rmsd_angs'])
                                for p in pool['candidates']}
    folds = {r['case_id']: r['cluster_id']
             for r in csv.DictReader(open(paths.CASF_FOLDS))}
    ids = [r['case_id'] for r in meta if r['condition'] == 'L2']
    assert len(ids) == DENOMINATOR, f'expected {DENOMINATOR} L2 targets, got {len(ids)}'
    return rmsd, folds, ids


# --------------------------------------------------------------------------- #
# evaluation (always available)
# --------------------------------------------------------------------------- #
def evaluate(out_dir: Path | None = None, with_baselines: bool = True) -> dict:
    """Recompute CASF L2 metrics and pairwise contrasts from the frozen lock."""
    out_dir = Path(out_dir or paths.CASF_OUT)
    lock, doc = _lock(out_dir)
    rmsd, folds, ids = official_labels()
    groups = [folds[c] for c in ids]

    metrics, hits, strict, top3 = {}, {}, {}, {}
    for arm, rows in doc['arms'].items():
        by_case = {r['case_id']: r for r in rows}
        hit, within, any3 = [], [], []
        for case in ids:
            row = by_case[case]
            score = np.asarray(row['scores'], float)
            label = np.asarray([rmsd[case][p] for p in row['poses']], float)
            order = np.argsort(-score, kind='stable')
            hit.append(int(label[order[0]] <= THRESHOLD))
            within.append(int(label[order[0]] < THRESHOLD))
            any3.append(int((label[order[:3]] <= THRESHOLD).any()))
        hits[arm] = np.array(hit)
        strict[arm] = int(np.sum(within))
        top3[arm] = int(np.sum(any3))
        metrics[arm] = dict(
            top1=int(hits[arm].sum()), n=len(ids),
            pct=round(100 * float(hits[arm].mean()), 2),
            strict_top1=strict[arm], top3=top3[arm],
            macro=round(stats.macro_by_group(hits[arm], groups), 2),
            fallbacks=int(sum(by_case[c]['fallback'] for c in ids)))

    contrasts = {f'{a} - {b}': _paired(hits[a], hits[b], groups)
                 for a, b in CONTRASTS if a in hits and b in hits}

    result = dict(n=len(ids), unit='protein_component',
                  groups=len(set(groups)),
                  evaluation_set='CASF-2016 docking power L2 (285 targets)',
                  metrics=metrics, contrasts=contrasts,
                  prediction_lock_sha256=lock['predictions_sha256'],
                  labels_read_after_lock=True, no_crystal_in_pool=True)

    if with_baselines:
        result['baselines'] = _baseline_table(doc['arms'], rmsd, ids, folds, groups,
                                              hits, out_dir)

    (out_dir / 'metrics.json').write_text(json.dumps(result, indent=1))
    if result.get('baselines'):
        # Keep the baseline block as its own file: it is the part a reviewer
        # checks when asking "was GNINA really re-run, or copied?".
        (out_dir / 'baselines.json').write_text(
            json.dumps(result['baselines'], indent=1))
    _render(result)
    return result


def _paired(a: np.ndarray, b: np.ndarray, groups: list[str]) -> dict:
    diffs: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for i, group in enumerate(groups):
        diffs[group][0] += int(a[i]) - int(b[i])
        diffs[group][1] += 1
    observed, low, high, p = stats.cluster_bootstrap(diffs)
    rescued, broke = stats.paired_counts(a, b)
    return dict(delta_pp=round(observed, 2), ci95=[round(low, 2), round(high, 2)],
                p=p, rescued=rescued, broke=broke)


def _baseline_table(arms, rmsd, ids, folds, groups, hits, out_dir: Path) -> dict:
    """Baselines on the identical candidate pool.

    Two sources, kept apart on purpose:

    ``live``
        methods whose per-pose scores exist in ``baselines/casf_l2/`` and are
        therefore recomputed here — GNINA, IGModel, DeepRMSD.  Their hits come
        from the same 20 poses our model scored, so the contrast is paired.
    ``frozen``
        methods whose scorers are gone (GenScore / RTMScore / PIGNet).  Their
        numbers are read from the archive evidence file and are labelled as
        such, never mixed into the paired contrasts.

    ``reference_arm`` is the delivered model the contrasts are computed against.
    """
    from .baselines import load as base_load

    frozen: dict[str, dict] = {}
    evidence = paths.EVIDENCE / 'casf_baselines.json'
    if evidence.is_file():
        doc = json.loads(evidence.read_text())
        # A method that has just been re-scored appears in ``live``; keeping its
        # archived copy would list it twice with two different numbers, so the
        # live registry keys win and the frozen entry is dropped.
        live_keys = {item.key for item in _live_baselines()}
        live_names = {item.label for item in _live_baselines()}
        frozen = {}
        for label, value in doc.get('metrics', {}).items():
            if label in arms or label in live_names:
                continue
            if FROZEN_ALIASES.get(label) in live_keys:
                continue
            frozen[label] = value

    # The cached baselines are aligned to the frozen pose order, so the labels
    # must be too: CASF stores RMSD as pose_id -> value, not as an array.
    aligned = {case: np.array([rmsd[case][p] for p in _pose_order(case)], float)
               for case in ids}
    live: dict[str, dict] = {}
    live_hits: dict[str, dict[str, int]] = {}
    loaded = base_load.load_all('casf_l2', ids, _pose_order)
    for item in loaded.values():
        per_case = item.top1_hits(aligned, THRESHOLD)
        if not per_case:
            continue
        live_hits[item.baseline.label] = per_case
        values = np.array(list(per_case.values()), int)
        live[item.baseline.label] = dict(
            role=item.baseline.role, top1=int(values.sum()), n=len(ids),
            scored=len(values),
            pct=round(100 * float(values.sum()) / max(len(values), 1), 2),
            pct_full=round(100 * float(values.sum()) / len(ids), 2),
            macro=round(stats.macro_by_group(values,
                                            [folds[c] for c in per_case]), 2),
            direction='higher' if item.baseline.direction > 0 else 'lower',
            coverage=item.coverage)

    contrasts: dict[str, dict] = {}
    if live_hits:
        paired = {arm: {case: int(hit[i]) for i, case in enumerate(ids)}
                  for arm, hit in hits.items()}
        paired.update(live_hits)
        reference = 'VG2QI' if 'VG2QI' in paired else next(iter(paired))
        contrasts = base_load_contrasts(paired, reference, folds, ids)

    #: record a repository-relative path when possible so the metrics file is
    #: portable across machines (the archived copy records the build-server path)
    source = None
    if evidence.is_file():
        try:
            source = evidence.relative_to(paths.ROOT).as_posix()
        except ValueError:
            source = str(evidence)
    return dict(live=live, live_contrasts=contrasts,
                frozen_metrics=frozen,
                frozen_source=source,
                frozen_note='GenScore / RTMScore / PIGNet 的适配器与权重随退役轮次'
                            '丢失，无法重新打分；数值取自冻结的归档证据，不参与配对检验。')


def _live_baselines():
    """Registry entries whose score cache exists for CASF."""
    from .baselines import paths as base_paths
    from .baselines.registry import BASELINES
    out = []
    for baseline in BASELINES.values():
        if 'casf_l2' not in baseline.cohorts or baseline.family is None:
            continue
        folder = base_paths.cache_family('casf_l2', baseline.family)
        if folder and folder.is_dir() and any(folder.glob('*.json')):
            out.append(baseline)
    return out


def base_load_contrasts(paired: dict[str, dict[str, int]], reference: str,
                        folds: dict[str, str], ids: list[str]) -> dict:
    """Paired cluster bootstrap of ``reference - other`` over protein components."""
    from .baselines import contrasts as base_contrasts
    return base_contrasts.contrasts(paired, reference, {c: folds[c] for c in ids},
                                    [k for k in paired if k != reference])


from functools import lru_cache


@lru_cache(maxsize=1)
def _load_pose_order() -> dict[str, tuple[str, ...]]:
    """Frozen candidate order of every CASF L2 target, read once."""
    meta = json.loads((paths.QUANTUM_EVIDENCE / 'casf_metadata.json').read_text())
    return {row['case_id']: tuple(row['pose_ids'])
            for row in meta if row['condition'] == 'L2'}


def _pose_order(case: str) -> tuple[str, ...]:
    return _load_pose_order().get(case, ())


def _render(result: dict) -> None:
    print(f"\n=== {result['evaluation_set']} ===")
    print(f"{'arm':<16}{'Top1':>6}{'%':>8}{'<2A':>6}{'Top3':>6}{'macro':>8}{'fb':>5}")
    for arm in sorted(result['metrics'], key=lambda k: -result['metrics'][k]['top1']):
        row = result['metrics'][arm]
        print(f"{arm:<16}{row['top1']:>6}{row['pct']:>8.2f}{row['strict_top1']:>6}"
              f"{row['top3']:>6}{row['macro']:>8.2f}{row['fallbacks']:>5}")

    table = result.get('baselines') or {}
    live = table.get('live') or {}
    if live:
        print('\npublic baselines re-scored on the identical candidate pool:')
        print(f"{'method':<26}{'Top1':>10}{'%':>8}{'%full':>8}{'macro':>8}")
        for key in sorted(live, key=lambda k: -live[k]['pct_full']):
            row = live[key]
            shown = (f"{row['top1']}" if row['scored'] == row['n']
                     else f"{row['top1']}/{row['scored']}")
            print(f"{key:<26}{shown:>10}{row['pct']:>8.2f}"
                  f"{row['pct_full']:>8.2f}{row['macro']:>8.2f}")

    print('\npaired contrasts (+ = ours better):')
    for key, value in result['contrasts'].items():
        print(f"{key:<24}{value['delta_pp']:>+7.2f} pp  "
              f"[{value['ci95'][0]:+6.2f},{value['ci95'][1]:+6.2f}]  "
              f"p={value['p']:<8.4g} +{value['rescued']}/-{value['broke']}")
    if table.get('live_contrasts'):
        print()
        for key, value in table['live_contrasts'].items():
            print(f"{key:<24}{value['delta_pp']:>+7.2f} pp  "
                  f"[{value['ci95'][0]:+6.2f},{value['ci95'][1]:+6.2f}]  "
                  f"p={value['p']:<8.4g} +{value['rescued']}/-{value['broke']}")

    frozen = table.get('frozen_metrics') or {}
    if frozen:
        print('\nfrozen baseline metrics (archive evidence; scorers retired):')
        print(f"{'method':<28}{'Top1':>6}{'%':>8}{'macro':>8}")
        for key in sorted(frozen, key=lambda k: -frozen[k]['top1']):
            row = frozen[key]
            print(f"{key:<28}{row['top1']:>6}{row['pct']:>8.2f}{row['macro']:>8.2f}")


# --------------------------------------------------------------------------- #
# scoring (needs the feature archives)
# --------------------------------------------------------------------------- #
def available_arms() -> tuple[list[str], list[str]]:
    """``(scorable, blocked)`` arms, given which feature archives exist."""
    has_residue = _residue_archive() is not None
    scorable = list(SCORABLE_ARMS)
    blocked = []
    if has_residue:
        scorable += list(RESIDUE_ARMS) + list(SLIM_RESIDUE_ARMS)
    else:
        blocked = list(RESIDUE_ARMS) + list(SLIM_RESIDUE_ARMS)
    return scorable, blocked


def _residue_archive() -> Path | None:
    """The 1,470-d CASF residue moments, if a copy survived."""
    override = os.environ.get('POSE_RANKER_CASF_RESIDUE')
    candidates = [Path(override)] if override else []
    #: the archive lived in a retired round and is *not* part of this release
    candidates.append(paths.CASF_STATE / 'casf_transfer' / 'features.npz')
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def score(arms: list[str] | None = None, model_dir: Path | None = None,
          out_dir: Path | None = None) -> dict:
    """Score CASF L2 with the delivered boosters and lock the predictions.

    Refuses (rather than approximates) any arm whose blocks are unavailable: a
    table computed on a different feature set would not be comparable to the one
    it replaces.
    """
    paths.add_lightgbm_path()
    import lightgbm as lgb

    scorable, blocked = available_arms()
    arms = [a for a in (arms or (features.ARMS + features.SLIM_ARMS)) if a in scorable]
    if not arms:
        raise RuntimeError(f'no scorable arms; blocked: {blocked}')
    model_dir = Path(model_dir or paths.OUT).resolve()
    out_dir = Path(out_dir or paths.CASF_OUT)
    residue = _residue_archive()

    meta = json.loads((paths.QUANTUM_EVIDENCE / 'casf_metadata.json').read_text())
    blocks = np.load(paths.QUANTUM_EVIDENCE / 'casf_features.npz')
    residue_moments = np.load(residue)['g'] if residue else None
    idx = [i for i, r in enumerate(meta) if r['condition'] == 'L2']
    assert len(idx) == DENOMINATOR

    predictions, fallback = {}, {}
    for arm in arms:
        per_case = []
        for i in idx:
            case = meta[i]['case_id']
            n = len(meta[i]['pose_ids'])
            poses = meta[i]['pose_ids']
            if arm in RESIDUE_ARMS or arm in SLIM_RESIDUE_ARMS:
                if residue_moments is None:
                    raise RuntimeError(f'{arm} needs the residue archive')
                res = residue_moments[i, :n]
            else:
                res = np.zeros((n, 1470), dtype='f4')
            ok = bool(blocks['valid'][i, :n].all())
            fallback.setdefault(arm, {})[case] = not ok
            if not ok:
                per_case.append(dict(case_id=case, poses=poses,
                                     scores=(-blocks['vina'][i, :n]).tolist(),
                                     fallback=True))
                continue
            if arm in features.SLIM_SPECS:
                x = features.slim_case_matrix(arm, blocks['v'][i, :n], blocks['q'][i, :n],
                                              blocks['g'][i, :n], res, blocks['b'][i, :n])
            else:
                x = features.full_case_matrix(arm, blocks['v'][i, :n], blocks['q'][i, :n],
                                              blocks['g'][i, :n], res, blocks['b'][i, :n])
            seeds = [lgb.Booster(model_file=str(model_dir / f'model_{arm}_seed{s}.txt'))
                     .predict(x, num_threads=16) for s in features.SEEDS]
            residual = np.mean(seeds, axis=0)
            score_array = -blocks['vina'][i, :n] + blocks['scale'][i] * (
                residual - residual.mean())
            per_case.append(dict(case_id=case, poses=poses,
                                 scores=score_array.tolist(), fallback=False))
        predictions[arm] = per_case
        print(f'{arm} fallbacks={sum(fallback[arm].values())}', flush=True)

    predictions['Vina'] = [dict(case_id=meta[i]['case_id'],
                                poses=meta[i]['pose_ids'],
                                scores=(-blocks['vina'][i, :len(meta[i]['pose_ids'])]).tolist(),
                                fallback=False) for i in idx]

    out_dir.mkdir(parents=True, exist_ok=True)
    doc = dict(arms=predictions, protocol=dict(
        evaluation_set='CASF-2016 docking power L2',
        candidate_set='official decoys -> Vina top20 internal cascade',
        crystal_in_pool=False, denominator=DENOMINATOR,
        fallback='whole-case Vina when any pose lacks valid quantum features',
        seeds=list(features.SEEDS), rounds=features.ROUNDS, hyper=features.HYPER))
    blob = json.dumps(doc, sort_keys=True).encode()
    (out_dir / 'predictions.json').write_bytes(blob)
    lock = dict(predictions_sha256=hashlib.sha256(blob).hexdigest(),
                labels_read=False, denominator=DENOMINATOR,
                residue_archive=str(residue) if residue else None,
                arms=sorted(predictions),
                model_sha256={str(model_dir / f'model_{a}_seed{s}.txt'):
                              _sha(model_dir / f'model_{a}_seed{s}.txt')
                              for a in arms for s in features.SEEDS})
    (out_dir / 'prediction_lock.json').write_text(json.dumps(lock, indent=1))
    print('locked', lock['predictions_sha256'])
    return doc
