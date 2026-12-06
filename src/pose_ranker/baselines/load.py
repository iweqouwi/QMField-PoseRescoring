"""Read baseline scores from the caches, in one canonical form.

Three cache shapes exist because six adapters were written at different times::

    dict     {"GenScore_GT_0.0_single": [20 floats], "…_ensemble": [20 floats]}
    records  [{"pose_id": …, "cnn_score": …, "cnn_affinity": …}, …]
    flat     vina.csv  case_id,pose_id,vina_score

This module flattens all three into the same thing — *one float per pose, in the
caller's pose order, already oriented so higher is better* — so no consumer ever
touches a raw payload again.  That is the whole point: a sign flip is the only
baseline bug that still yields a believable number.

Three cases are distinguished on purpose
----------------------------------------
``ok``        a score for every requested pose
``partial``  scored, but the cache has fewer poses than the model's candidate set
``missing``   the baseline never scored this case (adapter failure, timeout, or
              the model was run after the cohort was frozen)

``missing`` is **not an error**.  The published tables report ``scored`` next to
``n`` for exactly this reason: a baseline that only covers part of the cohort must
not be credited with the cases it never saw.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import paths
from .registry import BASELINES, Baseline

OK, PARTIAL, MISSING = 'ok', 'partial', 'missing'


@dataclass
class Loaded:
    """Scores for one baseline across a cohort.

    ``scores``   case -> array aligned to the requested pose order (higher better)
    ``status``   case -> :data:`OK` / :data:`PARTIAL` / :data:`MISSING`
    """

    baseline: Baseline
    scores: dict[str, np.ndarray] = field(default_factory=dict)
    status: dict[str, str] = field(default_factory=dict)

    def __len__(self) -> int:
        return sum(1 for s in self.status.values() if s == OK)

    @property
    def coverage(self) -> dict:
        counted: dict[str, int] = defaultdict(int)
        for state in self.status.values():
            counted[state] += 1
        return dict(n=len(self.status), **{k: counted.get(k, 0)
                                           for k in (OK, PARTIAL, MISSING)})

    def top1_hits(self, rmsd: dict[str, np.ndarray], threshold: float = 2.0) -> dict[str, int]:
        """``case -> 1/0`` for cases that are fully scored; absent cases are skipped."""
        hits = {}
        for case, score in self.scores.items():
            if self.status[case] != OK:
                continue
            labels = np.asarray(rmsd[case], float)
            hits[case] = int(labels[int(np.argmax(score))] <= threshold)
        return hits


# --------------------------------------------------------------------------- #
# raw payload -> pose_id -> float
# --------------------------------------------------------------------------- #
def parse_payload(payload: dict, baseline: Baseline) -> dict[str, float] | None:
    """One cached case document -> ``pose_id -> raw score``, or ``None`` if it failed."""
    if not payload:
        return None
    if baseline.score_key is None:
        return None
    # explicit failure marker; ``ok`` is absent on adapters that always succeed
    if payload.get('ok') is False or payload.get('status') not in (None, 'OK'):
        return None

    scores = payload.get('scores')
    pose_ids = payload.get('pose_ids') or payload.get('pose_order')

    if isinstance(scores, dict):
        series = scores.get(baseline.score_key)
        if series is None or pose_ids is None or len(series) != len(pose_ids):
            return None
        return {str(p): float(v) for p, v in zip(pose_ids, series)
                if v is not None and np.isfinite(float(v))}

    if isinstance(scores, list):
        # either a list of floats (paired with pose_ids) or a list of records
        if scores and isinstance(scores[0], dict):
            out = {}
            for record in scores:
                pose = record.get('pose_id')
                value = record.get(baseline.score_key)
                if pose is None or value is None:
                    continue
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(value):
                    out[str(pose)] = value
            return out or None
        if pose_ids is None or len(scores) != len(pose_ids):
            return None
        return {str(p): float(v) for p, v in zip(pose_ids, scores)
                if v is not None and np.isfinite(float(v))}

    # GNINA's cache uses the same shape as its record list but keeps the list
    # under "poses" instead of "scores"
    records = payload.get('poses')
    if isinstance(records, list):
        out = {}
        for record in records:
            pose, value = record.get('pose_id'), record.get(baseline.score_key)
            if pose is None or value is None:
                continue
            value = float(value)
            if np.isfinite(value):
                out[str(pose)] = value
        return out or None
    return None


# --------------------------------------------------------------------------- #
# cohort-level loading
# --------------------------------------------------------------------------- #
def load(cohort: str, baseline: Baseline, case_ids: list[str],
         pose_order=None) -> Loaded:
    """Load one baseline over ``case_ids``.

    ``pose_order``
        ``None`` keeps whatever order the cache used and returns dict-like
        arrays keyed by the cache order.  Pass a callable ``case -> sequence of
        pose ids`` to align every baseline to the model's candidate order, which
        is mandatory before any paired comparison.
    """
    loaded = Loaded(baseline=baseline)
    family = paths.cache_family(cohort, baseline.family)
    if family is None or not family.is_dir():
        for case in case_ids:
            loaded.status[case] = MISSING
        return loaded

    for case in case_ids:
        path = family / f'{case}.json'
        if not path.is_file():
            loaded.status[case] = MISSING
            continue
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError):
            loaded.status[case] = MISSING
            continue
        table = parse_payload(payload, baseline)
        if not table:
            loaded.status[case] = MISSING
            continue

        wanted = tuple(pose_order(case)) if pose_order else tuple(table)
        if not set(wanted).issubset(table):
            loaded.status[case] = MISSING
            continue
        raw = np.array([table[p] for p in wanted], float)
        loaded.scores[case] = baseline.direction * raw
        # PARTIAL when the adapter scored fewer poses than the case actually has
        # candidates.  The comparison still uses the case (the arm it is paired
        # against sees the same set) but the deficit is reported, never hidden.
        loaded.status[case] = PARTIAL if len(table) < len(wanted) else OK
    return loaded


def load_all(cohort: str, case_ids: list[str], pose_order=None,
             include_reference: bool = False) -> dict[str, Loaded]:
    """Every cached baseline that claims ``cohort``, keyed by registry key."""
    out = {}
    for key, baseline in BASELINES.items():
        if cohort not in baseline.cohorts:
            continue
        if baseline.is_reference and not include_reference:
            continue                                            # Vina comes from the tensor
        if baseline.family is None:
            continue
        out[key] = load(cohort, baseline, case_ids, pose_order)
    return out


def load_vina_csv(cohort: str, case_ids: list[str]) -> Loaded:
    """Vina from a flat ``vina.csv`` (present for E2, authoritative there)."""
    baseline = BASELINES['vina']
    loaded = Loaded(baseline=baseline)
    path = paths.vina_csv(cohort)
    if not path.is_file():
        for case in case_ids:
            loaded.status[case] = MISSING
        return loaded
    grouped: dict[str, dict[str, float]] = defaultdict(dict)
    with path.open() as handle:
        for row in csv.DictReader(handle):
            grouped[row['case_id']][row['pose_id']] = float(row['vina_score'])
    for case in case_ids:
        table = grouped.get(case)
        if not table:
            loaded.status[case] = MISSING
            continue
        # Vina energies are negative-is-good: flip so higher is better
        ordered = dict(sorted(table.items()))
        loaded.scores[case] = -np.array([ordered[p] for p in ordered], float)
        loaded.status[case] = OK
    return loaded


def extra_channels(cohort: str, baseline_key: str, case: str) -> dict[str, dict[str, float]]:
    """Secondary numeric fields of one case (``cnn_affinity``, ``pred_rmsd``, …).

    Used by diagnostics only — never by a reported comparison.  A single
    baseline can expose several heads and looking at all of them is how a
    suspicious agreement gets noticed.
    """
    baseline = BASELINES[baseline_key]
    family = paths.cache_family(cohort, baseline.family)
    if family is None:
        return {}
    path = family / f'{case}.json'
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    out = {}
    records = payload.get('poses')
    if isinstance(records, list):
        for name in baseline.extras:
            values = {}
            for record in records:
                pose, value = record.get('pose_id'), record.get(name)
                if pose is not None and value is not None:
                    values[str(pose)] = float(value)
            if values:
                out[name] = values
    scores = payload.get('scores')
    if isinstance(scores, dict):
        for name in baseline.extras:
            if name in scores and payload.get('pose_ids'):
                out[name] = {str(p): float(v)
                             for p, v in zip(payload['pose_ids'], scores[name])}
    return out
