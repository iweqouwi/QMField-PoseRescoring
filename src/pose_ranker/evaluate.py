"""Score the E2 cohort, lock the predictions, then read the labels.

One evaluation set, one contract
--------------------------------
The E2 four-layer isolated cohort (405 cases, 314 never seen before this round)
is the **only** reported benchmark.  The sequence is deliberately rigid:

1. resolve membership from the frozen cohort lock — never from a model score;
2. score every case with every arm and write the predictions;
3. hash the predictions and write ``prediction_lock.json`` with
   ``labels_read=false``;
4. only then read RMSD and compute metrics, contrasts and the never-seen subset.

Step 4 re-hashes ``predictions.json`` and refuses to run if it no longer matches
the lock.  That is the integrity check: a metric cannot be recomputed against
predictions that were edited after the fact.

Why the labels are re-read rather than stored
---------------------------------------------
The labels live in ``e2_labels.npz``, produced by the tensor builder from the
prepared pool.  Re-reading them at evaluation time means the metric depends on
the pool, not on a hand-copied table in a document.

Contrasts
---------
Paired over the receptor cluster (:mod:`pose_ranker.stats`), against every arm
and every baseline with cached scores (:mod:`pose_ranker.baselines`).
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from . import features, paths, stats

#: the honest ablation pairs for the delivered full model
FULL_CONTRASTS = [('VQ', 'V'), ('VGQ', 'VG'), ('VRQ', 'VR'),
                  ('VG2Q', 'VG2'), ('VG2Q', 'VG2Q_shuffle'),
                  ('VG2Q', 'VG2Q_zero'), ('VG2Q', 'VG')]
#: the slim-geometry pairs, ending at the delivered ``VQ_L3``
SLIM_CONTRASTS = [('VQ_L1', 'VG_L1'), ('VQ_L2', 'VG_L2'), ('VQ_L3', 'VG_L3'),
                  ('VQ_L3', 'VQ_L3_shuffle'), ('VQ_L3', 'VQ_L3_zero'),
                  ('VQ_L3', 'VG2QI')]

THRESHOLD = 2.0


def _sha(path: Path) -> str:
    return features.sha(path)


def member_list(key: str = 'members_primary') -> list[str]:
    return json.loads(paths.E2_COHORT_LOCK.read_text())[key]


def pose_order(case: str) -> tuple[str, ...]:
    """Frozen candidate order of one case, read from the tensor cache."""
    with np.load(paths.E2 / '_vqgb' / f'{case}.npz') as arrays:
        return tuple(arrays['pose_ids'].tolist())


# --------------------------------------------------------------------------- #
# step 1-3: score and lock
# --------------------------------------------------------------------------- #
def score(members: list[str] | None = None,
          arms: list[str] | None = None,
          family: str = 'full',
          model_dir: Path | None = None,
          out_dir: Path | None = None) -> dict:
    """Write ``predictions.json`` + ``prediction_lock.json`` for the E2 cohort."""
    paths.add_lightgbm_path()
    import lightgbm as lgb

    members = members or member_list()
    arms = arms or (features.ARMS if family == 'full' else features.SLIM_ARMS)
    build = features.matrix if family == 'full' else features.slim_matrix
    model_dir = Path(model_dir or paths.OUT).resolve()
    out_dir = Path(out_dir or paths.E2_OUT)

    blk = features.Blocks(prefix='e2')
    rows = np.array([blk.pos[c] for c in members])
    vina = blk.f['b'][rows]
    scores: dict[str, list] = {}
    for arm in arms:
        x = build(blk, arm, rows)
        seeds = []
        for seed in features.SEEDS:
            booster = lgb.Booster(model_file=str(model_dir / f'model_{arm}_seed{seed}.txt'))
            seeds.append(booster.predict(x.reshape(-1, x.shape[-1]), num_threads=32)
                         .reshape(len(rows), features.POSES_PER_CASE))
        scores[arm] = (-vina + np.mean(seeds, axis=0)).tolist()
        print(f'{arm} scored n={len(rows)}', flush=True)
        del x
    scores['Vina'] = (-vina).tolist()

    out_dir.mkdir(parents=True, exist_ok=True)
    doc = dict(members=members, scores=scores,
               protocol=dict(denominator=len(members),
                             candidates_per_case=features.POSES_PER_CASE,
                             init_score='-z(Vina) per case',
                             seeds=list(features.SEEDS), rounds=features.ROUNDS,
                             no_whole_case_fallback=True))
    blob = json.dumps(doc, sort_keys=True).encode()
    (out_dir / 'predictions.json').write_bytes(blob)
    lock = dict(predictions_sha256=hashlib.sha256(blob).hexdigest(),
                labels_read=False, cohort_sha256=_sha(paths.E2_COHORT_LOCK),
                n=len(members),
                model_sha256={str(model_dir / f'model_{a}_seed{s}.txt'):
                              _sha(model_dir / f'model_{a}_seed{s}.txt')
                              for a in arms for s in features.SEEDS})
    (out_dir / 'prediction_lock.json').write_text(json.dumps(lock, indent=1))
    print('locked', lock['predictions_sha256'])
    return doc


# --------------------------------------------------------------------------- #
# step 4: read labels, compute metrics
# --------------------------------------------------------------------------- #
def evaluate(family: str = 'full', with_baselines: bool = True,
             out_dir: Path | None = None) -> dict:
    """Recompute E2 metrics, contrasts, baseline table and the never-seen subset."""
    # Each arm family has its own prediction lock; reading the wrong one is how a
    # slim metric silently becomes a full-model metric.
    out_dir = Path(out_dir or (paths.E2_OUT if family == 'full'
                               else paths.E2_SLIM_OUT))
    lock = json.loads((out_dir / 'prediction_lock.json').read_text())
    assert _sha(out_dir / 'predictions.json') == lock['predictions_sha256'], \
        'predictions.json does not match its lock — refusing to score'
    assert lock['labels_read'] is False, 'lock claims labels were already read'

    doc = json.loads((out_dir / 'predictions.json').read_bytes())
    cohort = json.loads(paths.E2_COHORT_LOCK.read_text())
    unseen = set(cohort.get('members_primary_unseen') or [])

    blk = features.Blocks(prefix='e2')
    labels = blk.y[[blk.pos[c] for c in doc['members']]]
    clusters = {r['case_id']: r['cluster']
                for r in csv.DictReader(open(paths.E2_CANDIDATES))}
    groups = [clusters[c] for c in doc['members']]
    rmsd = {case: labels[i] for i, case in enumerate(doc['members'])}
    group_of = dict(zip(doc['members'], groups))

    hits: dict[str, np.ndarray] = {}
    macro: dict[str, float] = {}
    for arm in doc['scores']:
        score_array = np.asarray(doc['scores'][arm], float)
        hit = stats.hit_vector(score_array, labels, THRESHOLD)
        hits[arm] = hit
        macro[arm] = round(stats.macro_by_group(hit, groups), 2)

    table = {k: dict(top1=int(v.sum()), n=len(v),
                     pct=round(100 * float(v.mean()), 2), macro=macro[k])
             for k, v in hits.items()}

    contrasts = _contrasts(
        hits, 'VG2QI' if family == 'full' else 'VQ_L3', groups,
        FULL_CONTRASTS if family == 'full' else SLIM_CONTRASTS)

    reference = 'VG2QI' if family == 'full' else 'VQ_L3'
    result = dict(n=len(doc['members']), clusters=len(set(groups)),
                  evaluation_set='E2 four-layer isolated cohort',
                  reference_arm=reference,
                  metrics=table, contrasts=contrasts,
                  prediction_lock_sha256=lock['predictions_sha256'],
                  labels_read_after_lock=True)

    if with_baselines:
        from .baselines import contrasts as base_contrasts
        from .baselines import load as base_load

        loaded = base_load.load_all('e2_405', doc['members'], pose_order)
        base_rows, base_hits = {}, {}
        for key, item in loaded.items():
            pair = item.top1_hits(rmsd, THRESHOLD)
            base_hits[item.baseline.label] = pair
            values = np.array(list(pair.values()), int) if pair else np.zeros(0, int)
            base_rows[item.baseline.label] = dict(
                role=item.baseline.role, top1=int(values.sum()),
                n=len(doc['members']), scored=len(values),
                # pct is over the cases the method actually scored; pct_full
                # treats an unscored case as a miss.  Reporting both is the only
                # way a partially covered method cannot look better than it is.
                pct=round(100 * float(values.sum()) / max(len(values), 1), 2),
                pct_full=round(100 * float(values.sum()) / len(doc['members']), 2),
                macro=round(stats.macro_by_group(values,
                                                 [group_of[c] for c in pair]), 2)
                if pair else 0.0,
                direction=('higher' if item.baseline.direction > 0 else 'lower'),
                coverage=item.coverage)
        result['baselines'] = base_rows
        result['baseline_contrasts'] = base_contrasts.contrasts(
            {**hits_as_dict(hits, doc['members']), **base_hits},
            reference, group_of)

    subset = _subset_report(doc, labels, groups, hits, unseen, family)
    if subset:
        result['unseen_subset'] = subset

    (out_dir / 'metrics.json').write_text(json.dumps(result, indent=1))
    _render(result, family)
    return result


def hits_as_dict(hits: dict[str, np.ndarray], members: list[str]) -> dict[str, dict[str, int]]:
    return {arm: {case: int(hit[i]) for i, case in enumerate(members)}
            for arm, hit in hits.items()}


def _contrasts(hits, reference, groups, pairs) -> dict[str, dict]:
    out = {}
    reference_hit = hits[reference]
    for a, b in pairs:
        if a not in hits or b not in hits:
            continue
        out[f'{a} - {b}'] = _paired(hits[a], hits[b], groups)
    if reference in hits and reference != 'VG2QI':
        out[f'{reference} - Vina'] = _paired(hits[reference], hits['Vina'], groups)
    elif 'VG2QI' in hits:
        out['VG2QI - Vina'] = _paired(hits['VG2QI'], hits['Vina'], groups)
    return out


def _paired(a, b, groups) -> dict:
    from collections import defaultdict
    diffs: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for i, group in enumerate(groups):
        diffs[group][0] += int(a[i]) - int(b[i])
        diffs[group][1] += 1
    observed, low, high, p = stats.cluster_bootstrap(diffs)
    rescued, broke = stats.paired_counts(a, b)
    return dict(delta_pp=round(observed, 2), ci95=[round(low, 2), round(high, 2)],
                p=p, rescued=rescued, broke=broke)


def _subset_report(doc, labels, groups, hits, unseen: set, family: str) -> dict | None:
    """Same tables restricted to members never used in an earlier analysis."""
    if not unseen:
        return None
    keep = [i for i, c in enumerate(doc['members']) if c in unseen]
    if len(keep) < 20:
        return None
    sub = {k: np.array([v[i] for i in keep]) for k, v in hits.items()}
    sub_groups = [groups[i] for i in keep]
    table = {k: dict(top1=int(v.sum()), n=len(v),
                     pct=round(100 * float(v.mean()), 2),
                     macro=round(stats.macro_by_group(v, sub_groups), 2))
             for k, v in sub.items()}
    out = {'n': len(keep), 'clusters': len(set(sub_groups)), 'metrics': table,
           'contrasts': _contrasts(
               sub, 'VG2QI' if family == 'full' else 'VQ_L3', sub_groups,
               FULL_CONTRASTS if family == 'full' else SLIM_CONTRASTS)}
    return out


def _render(result: dict, family: str) -> None:
    print(f"\n=== E2 cohort (n={result['n']}, clusters={result['clusters']}) ===")
    _print_table(result['metrics'])
    if result.get('baselines'):
        print()
        _print_baselines(result['baselines'])
    print()
    _print_contrasts(result['contrasts'])
    if result.get('baseline_contrasts'):
        print(f"\npaired vs {result.get('reference_arm', 'VG2QI')} "
              f"(+ = ours better):")
        _print_contrasts(result['baseline_contrasts'])
    subset = result.get('unseen_subset')
    if subset:
        print(f"\n=== never-seen subset (n={subset['n']}, "
              f"clusters={subset['clusters']}) ===")
        _print_table(subset['metrics'])
        _print_contrasts(subset['contrasts'])


def _print_baselines(rows: dict) -> None:
    """Coverage is always visible: a method that scored fewer cases says so.

    ``%`` is over the cases the method scored; ``%full`` counts an unscored case
    as a miss, and the sort uses ``%full`` so partial coverage can never *help* a
    method's rank.
    """
    print(f"{'method':<26}{'role':<10}{'Top1':>10}{'%':>8}{'%full':>8}"
          f"{'macro':>8}{'n':>6}")
    for key in sorted(rows, key=lambda k: -rows[k]['pct_full']):
        row = rows[key]
        shown = (f"{row['top1']}" if row['scored'] == row['n']
                 else f"{row['top1']}/{row['scored']}")
        print(f"{key:<26}{row['role']:<10}{shown:>10}{row['pct']:>8.2f}"
              f"{row['pct_full']:>8.2f}{row['macro']:>8.2f}{row['n']:>6}")


def _print_table(table: dict) -> None:
    print(f"{'method':<24}{'Top1':>6}{'%':>8}{'macro':>8}")
    for key in sorted(table, key=lambda x: -table[x]['top1']):
        row = table[key]
        print(f"{key:<24}{row['top1']:>6}{row['pct']:>8.2f}{row['macro']:>8.2f}")


def _print_contrasts(items: dict) -> None:
    for key, value in items.items():
        print(f"{key:<24}{value['delta_pp']:>+7.2f} pp  "
              f"[{value['ci95'][0]:+6.2f},{value['ci95'][1]:+6.2f}]  "
              f"p={value['p']:<8.4g} +{value['rescued']}/-{value['broke']}")
