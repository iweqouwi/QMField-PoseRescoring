"""Statistics used by every reported number in the final model round.

Two primitives, both cluster-aware because a "case" is not an independent
observation: receptors repeat across cases, so the resampling unit is the
40 %-identity receptor cluster, never the case.

``cluster_bootstrap``
    Paired bootstrap over clusters of the *difference* in Top-1 hits between
    two methods, plus a two-sided sign-flip permutation p-value.  Paired is the
    point: both methods see the same candidates, so only the discordant cases
    carry information.

``macro_by_group``
    Unweighted mean of per-cluster accuracy.  Reported next to the pooled
    percentage so a result that is carried by a few large clusters is visible.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

REPS = 20000
SEED = 20261026


def cluster_bootstrap(diffs: dict, reps: int = REPS,
                      seed: int = SEED) -> tuple[float, float, float, float]:
    """``diffs``: cluster -> (sum(hit_a - hit_b), n).

    Returns ``(observed_pp, ci_low, ci_high, p_value)`` in percentage points.
    """
    groups = sorted(diffs)
    sums = np.array([diffs[g][0] for g in groups], float)
    sizes = np.array([diffs[g][1] for g in groups], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(groups), size=(reps, len(groups)))
    boot = 100.0 * sums[idx].sum(1) / sizes[idx].sum(1)
    observed = 100.0 * sums.sum() / sizes.sum()
    signs = rng.choice([-1.0, 1.0], size=(reps, len(groups)))
    p = float((np.abs((sums[None, :] * signs).sum(1)) >= abs(sums.sum()) - 1e-12).mean())
    return (float(observed), float(np.percentile(boot, 2.5)),
            float(np.percentile(boot, 97.5)), p)


def macro_by_group(hit: np.ndarray, groups: list[str]) -> float:
    """Unweighted mean of per-cluster Top-1 accuracy, in percent."""
    acc = defaultdict(lambda: [0, 0])
    for h, g in zip(hit, groups):
        acc[g][0] += int(h)
        acc[g][1] += 1
    return float(100.0 * np.mean([v[0] / v[1] for v in acc.values()]))


def paired_counts(hit_a: np.ndarray, hit_b: np.ndarray) -> tuple[int, int]:
    """``(rescued, broke)``: cases the first method wins / loses against the second."""
    return (int(((hit_a == 1) & (hit_b == 0)).sum()),
            int(((hit_a == 0) & (hit_b == 1)).sum()))


def hit_vector(scores: np.ndarray, rmsd: np.ndarray, threshold: float = 2.0) -> np.ndarray:
    """Top-1 hit per case. ``scores``/``rmsd`` are ``(n_cases, n_candidates)``."""
    y = np.asarray(rmsd, float)
    s = np.asarray(scores, float)
    return (y[np.arange(len(y)), s.argmax(1)] <= threshold).astype(int)


def table_row(hit: np.ndarray, groups: list[str]) -> dict:
    return dict(top1=int(hit.sum()), n=len(hit),
                pct=round(100 * float(hit.mean()), 2),
                macro=round(macro_by_group(hit, groups), 2))
