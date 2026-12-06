"""Baseline comparison layer — every non-quantum method the project compares against.

The delivered models are only interesting relative to what already exists, so the
baseline side of the project is a first-class package, not a pile of scripts.

What lives here
---------------
``registry``
    The authoritative catalogue: which method, which score key, and whether
    higher or lower is better.  Also records whether a method can still be
    **re-scored** as opposed to merely re-read from cache.
``paths``
    Where the per-cohort score caches live (state directory, not the repo).
``load``
    Flattens the three historical cache shapes into one canonical form:
    *one float per pose, in the caller's pose order, already higher-is-better*.
``contrasts``
    Paired cluster bootstrap tables and the fixed-width renderers.
``deeprmsd``
    The one baseline that had to be rebuilt from upstream (its adapter and
    checkpoint were lost with a retired round).

Coverage rule
-------------
Every method scores the **same** 20 candidate poses of the **same** 405 cases,
because the candidate pool is frozen before any method runs.  A method that only
covered part of the cohort is reported as ``top1/scored`` — never silently
credited with cases it did not see.

Command line
------------
::

    python -m pose_ranker.baselines inventory        # what caches exist
    python -m pose_ranker.baselines availability     # cache + rerun status
    python -m pose_ranker.baselines deeprmsd         # rebuild the lost baseline
    python -m pose_ranker.baselines report           # full comparison table
"""
from __future__ import annotations

__all__ = ['registry', 'paths', 'load', 'contrasts', 'deeprmsd']
