"""Rank the candidate poses of one case with a delivered model.

This is the inference entry point: given the per-pose blocks of one case, it
returns a ranking score per pose.  Higher is better; the predicted pose is
``argmax``.

Two model families are available:

``VG2QI``
    the delivered full model — 3,899 columns, ``init_score = -z(Vina)``.
``VQ_L3``
    the delivered quantum-first model — 251 columns, 43 % quantum.

Usage
-----
::

    from pose_ranker import score

    result = score.rank_case('VG2QI', v=v, q=q, g=g, res=res, b=b)
    best = result.argmax()

``v``(P,5) ``q``(P,27) ``g``(P,338) ``res``(P,1470) ``b``(P) follow the layout
documented in :mod:`pose_ranker.features`.  A case may carry fewer than 20
candidates; the blocks are built per case, so nothing is padded.

Fallback policy
---------------
If any pose of the case lacks a valid quantum block, every arm falls back to
plain Vina for that whole case — the same rule the CASF evaluation uses.  A
partial quantum block is never mixed with a full one, because that would make
the quantum term uninterpretable.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import features, paths


class Model:
    """A delivered model: three seeds of one LightGBM booster, averaged."""

    def __init__(self, name: str = 'VG2QI', model_dir: Path | None = None):
        if name not in paths.DELIVERED:
            raise ValueError(f'unknown delivered model: {name!r}; '
                             f'expected one of {sorted(paths.DELIVERED)}')
        self.name = name
        self.model_dir = Path(model_dir or paths.DELIVERED[name])
        paths.add_lightgbm_path()
        import lightgbm as lgb
        self._boosters = [
            lgb.Booster(model_file=str(self.model_dir / f'model_{name}_seed{seed}.txt'))
            for seed in features.SEEDS]

    @property
    def dims(self) -> int:
        return features.dims(self.name) if self.name == 'VG2QI' \
            else features.slim_dims(self.name)

    def tensor(self, v, q, g, res, b, seed: int = 42) -> np.ndarray:
        """Build the model input for one case (``(P, dims)``)."""
        if self.name == 'VG2QI':
            return features.case_matrix('VG2QI', v, q, g, res, b, seed)
        return features.case_matrix(self.name, v, q, g, res, b, seed)

    def rank(self, v, q, g, res, b, *, quantum_valid: bool | None = None) -> np.ndarray:
        """Ranking score per pose; higher is better.

        Blocks keep their input dtype on purpose: upcasting to float64 before the
        per-case statistics would shift the last bits of the tensor and make a
        single-case score differ from the archived batch prediction.
        """
        v = np.asarray(v)
        q = np.asarray(q)
        g = np.asarray(g)
        res = np.asarray(res)
        b = np.asarray(b)
        if quantum_valid is None:
            quantum_valid = bool(np.isfinite(q).all() and not (np.abs(q).sum(1) == 0).any())
        if not quantum_valid:
            return -b
        x = self.tensor(v, q, g, res, b)
        # Thread count is pinned to the batch evaluator's so a single-case score
        # is bit-comparable with the archived predictions (LightGBM sums
        # histogram contributions in thread order).
        seeds = [booster.predict(x, num_threads=32) for booster in self._boosters]
        residual = np.mean(seeds, axis=0)
        return -b + residual


def rank_case(model: str, *, v, q, g, res, b,
              model_dir: Path | None = None,
              quantum_valid: bool | None = None) -> np.ndarray:
    """Convenience wrapper: ``rank_case('VG2QI', v=..., q=..., g=..., res=..., b=...)``."""
    return Model(model, model_dir).rank(v, q, g, res, b, quantum_valid=quantum_valid)


def top1(scores, rmsd=None) -> int:
    """Index of the best pose (and, when labels are given, whether it is <= 2 A)."""
    index = int(np.argmax(np.asarray(scores, float)))
    if rmsd is None:
        return index
    return int(np.asarray(rmsd, float)[index] <= 2.0)
