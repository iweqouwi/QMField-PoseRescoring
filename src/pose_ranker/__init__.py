"""Delivered pose-ranking models — one model family, two configurations.

==========  ======  ===========================================================
model       dims    what it is
==========  ======  ===========================================================
``VG2QI``   3,899   LightGBM LambdaRank, 1,000 trees, quantum-conditioned
                    geometry.
``VQ_L3``      251   Same learner and split, geometry compressed
                    deterministically; quantum share 2.8 % -> 43 %.
==========  ======  ===========================================================

Both are *gradient-boosted decision trees*, not neural networks.  The
contribution is the quantum feature block plus the isolation protocol, not an
architecture.

Two benchmarks, two questions
-----------------------------
``E2 405`` (:mod:`pose_ranker.evaluate`)
    Four-layer isolated generalisation cohort — 405 cases, 314 never seen before
    this round.  Self-built, so it measures generalisation honestly but invites
    no direct comparison with a paper.
``CASF L2 285`` (:mod:`pose_ranker.casf`)
    The community's docking-power set.  The only place our numbers sit next to
    published ones on someone else's splits.

Both are reported for both models; every non-quantum method they are compared
against lives in :mod:`pose_ranker.baselines`.

Modules
-------
``paths``       every data/model location, all environment-overridable
``features``    feature blocks, the frozen learner, both tensor builders
``descriptors`` 10 published raw descriptors -> the 7 model columns
``splits``      the frozen development split (train/val + retired holdout)
``cohort``      the 405-case gate (G1 quantum availability, G2 near-native)
``train``       train the eleven ``VG2QI``-family arms or the eight slim arms
``evaluate``    score + lock E2 predictions, recompute E2 metrics
``casf``        score + lock CASF L2 predictions, recompute CASF metrics
``baselines``   every external method, its cache, and the paired contrasts
``score``       rank the candidates of one case
``stats``       cluster bootstrap, macro accuracy, paired counts

Command line
------------
::

    python -m pose_ranker split              # frozen development split
    python -m pose_ranker cohort             # freeze the 405-case cohort
    python -m pose_ranker train --family full
    python -m pose_ranker score-e2    --family full
    python -m pose_ranker evaluate-e2 --family full
    python -m pose_ranker score-casf
    python -m pose_ranker evaluate-casf
    python -m pose_ranker baselines availability
"""
from __future__ import annotations

__all__ = ['paths', 'features', 'descriptors', 'splits', 'cohort',
           'train', 'evaluate', 'casf', 'baselines', 'score', 'stats']

VERSION = '1.0.0-r2'
DELIVERED = ('VG2QI', 'VQ_L3')
BENCHMARKS = ('E2 405', 'CASF L2 285')
