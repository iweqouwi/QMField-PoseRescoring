"""Paired comparison tables: our arms against every baseline.

All four rules that make a comparison honest live here so no caller can forget
one:

1. **Paired.**  Every method ranks the *same* candidate poses of the same case.
   The comparison is per case, and only discordant cases carry information.
2. **Cluster resampling.**  Cases are not independent — receptors repeat across
   them.  The bootstrap resamples the receptor cluster, never the case.
3. **Coverage stated.**  A baseline that only scored part of the cohort is reported
   as ``top1/scored``, not ``top1/n``.  Crediting a method with cases it never
   saw is the single easiest way to inflate it.
4. **Top-1 is the primary metric, macro accuracy is shown next to it.**  A
   pooled percentage carried by a few large clusters looks identical to a
   broad improvement unless the unweighted per-cluster mean is displayed.

Nothing here reads a feature or a model: the inputs are already-locked
predictions and already-cached baseline scores.  That is what makes the tables
reproducible without a GPU.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .. import stats
from .load import Loaded
from .registry import BASELINES, Baseline


@dataclass
class Row:
    """One row of a comparison table."""

    label: str
    role: str
    top1: int
    n: int
    scored: int
    pct: float
    macro: float
    direction: str

    def as_dict(self) -> dict:
        return dict(label=self.label, role=self.role, top1=self.top1, n=self.n,
                    scored=self.scored, pct=self.pct, macro=self.macro,
                    direction=self.direction)


def hit_vector(scores: np.ndarray, rmsd: np.ndarray, threshold: float = 2.0) -> int:
    """1 if the highest-scoring pose is within ``threshold`` of native."""
    labels = np.asarray(rmsd, float)
    return int(labels[int(np.argmax(np.asarray(scores, float)))] <= threshold)


def table(rmsd: dict[str, np.ndarray], groups: dict[str, str],
          arms: dict[str, dict[str, np.ndarray]],
          baselines: dict[str, Loaded] | None = None,
          baselines_ref: dict[str, dict[str, np.ndarray]] | None = None) -> dict[str, Row]:
    """Build the full table.

    ``arms``           label -> case -> scores (our models; every case present)
    ``baselines``      registry key -> :class:`Loaded` (cached external scores)
    ``baselines_ref``  label -> case -> scores for methods whose per-pose scores
                       are not cached (Vina from the tensor, frozen predictions)
    """
    rows: dict[str, Row] = {}

    for label, per_case in arms.items():
        hits = {case: hit_vector(per_case[case], rmsd[case])
                for case in per_case if case in rmsd}
        values = np.array(list(hits.values()), int)
        rows[label] = Row(
            label=label, role='local', top1=int(values.sum()), n=len(values),
            scored=len(values),
            pct=round(100 * float(values.mean()), 2) if len(values) else 0.0,
            macro=round(stats.macro_by_group(values, [groups[c] for c in hits]), 2)
            if hits else 0.0,
            direction='higher')

    for label, per_case in (baselines_ref or {}).items():
        hits = {case: hit_vector(per_case[case], rmsd[case])
                for case in per_case if case in rmsd}
        values = np.array(list(hits.values()), int)
        baseline = _lookup(label)
        rows[label] = Row(
            label=label, role=baseline.role if baseline else 'reference',
            top1=int(values.sum()), n=len(rmsd), scored=len(values),
            pct=round(100 * float(values.sum()) / max(len(values), 1), 2),
            macro=round(stats.macro_by_group(values, [groups[c] for c in hits]), 2)
            if hits else 0.0,
            direction='higher')

    for key, loaded in (baselines or {}).items():
        hits = loaded.top1_hits(rmsd)
        values = np.array(list(hits.values()), int) if hits else np.zeros(0, int)
        rows[loaded.baseline.label] = Row(
            label=loaded.baseline.label, role=loaded.baseline.role,
            top1=int(values.sum()), n=len(rmsd), scored=len(values),
            pct=round(100 * float(values.sum()) / max(len(values), 1), 2),
            macro=round(stats.macro_by_group(values, [groups[c] for c in hits]), 2)
            if hits else 0.0,
            direction='higher' if loaded.baseline.direction > 0 else 'lower')
    return rows


def _lookup(label: str) -> Baseline | None:
    for baseline in BASELINES.values():
        if baseline.label == label:
            return baseline
    return None


def contrasts(hits: dict[str, dict[str, int]], reference: str,
              groups: dict[str, str], keys: list[str] | None = None) -> dict[str, dict]:
    """Paired cluster bootstrap of ``reference - other`` in percentage points.

    Only cases that **both** methods scored enter a pair, so a partially scored
    baseline cannot borrow strength from cases it never saw.
    """
    if reference not in hits:
        raise KeyError(f'reference {reference!r} not in hits')
    base = hits[reference]
    out = {}
    for key in (keys or [k for k in hits if k != reference]):
        other = hits.get(key)
        if other is None or key == reference:
            continue
        shared = [case for case in base if case in other]
        if not shared:
            continue
        diffs: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for case in shared:
            group = groups.get(case, case)
            diffs[group][0] += base[case] - other[case]
            diffs[group][1] += 1
        observed, low, high, p = stats.cluster_bootstrap(diffs)
        rescued = sum(1 for c in shared if base[c] == 1 and other[c] == 0)
        broke = sum(1 for c in shared if base[c] == 0 and other[c] == 1)
        out[key] = dict(delta_pp=round(observed, 2),
                        ci95=[round(low, 2), round(high, 2)], p=p,
                        rescued=rescued, broke=broke,
                        n_paired=len(shared),
                        n_clusters=len(diffs))
    return out


def hit_table(rmsd: dict[str, np.ndarray], arms: dict[str, dict[str, np.ndarray]],
              baselines: dict[str, Loaded] | None = None,
              baselines_ref: dict[str, dict[str, np.ndarray]] | None = None
              ) -> dict[str, dict[str, int]]:
    """``label -> case -> hit``, the input :func:`contrasts` needs."""
    hits: dict[str, dict[str, int]] = {}
    for label, per_case in arms.items():
        hits[label] = {case: hit_vector(per_case[case], rmsd[case])
                       for case in per_case if case in rmsd}
    for label, per_case in (baselines_ref or {}).items():
        hits[label] = {case: hit_vector(per_case[case], rmsd[case])
                       for case in per_case if case in rmsd}
    for _key, loaded in (baselines or {}).items():
        hits[loaded.baseline.label] = loaded.top1_hits(rmsd)
    return hits


def render(rows: dict[str, Row], *, order: str = 'top1') -> str:
    """Fixed-width table, best first, coverage always visible."""
    lines = [f"{'method':<26}{'role':<10}{'Top1':>10}{'%':>8}{'macro':>8}"]
    for row in sorted(rows.values(), key=lambda r: -getattr(r, order)):
        shown = (f'{row.top1}' if row.scored == row.n
                 else f'{row.top1}/{row.scored}')
        lines.append(f'{row.label:<26}{row.role:<10}{shown:>10}'
                     f'{row.pct:>8.2f}{row.macro:>8.2f}')
    return '\n'.join(lines)


def render_contrasts(items: dict[str, dict], reference: str) -> str:
    lines = [f'paired cluster bootstrap vs {reference}  (+ = reference better)']
    for key, value in sorted(items.items(), key=lambda kv: -kv[1]['delta_pp']):
        lines.append(f"  {key:<26}{value['delta_pp']:>+7.2f} pp  "
                     f"[{value['ci95'][0]:+6.2f},{value['ci95'][1]:+6.2f}]  "
                     f"p={value['p']:<9.4g} +{value['rescued']}/-{value['broke']}  "
                     f"n={value['n_paired']} cl={value['n_clusters']}")
    return '\n'.join(lines)
