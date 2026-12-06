"""Feature blocks and the two delivered models.

The learner is the *same* LightGBM listwise ranker for every arm; an "arm" is
one retraining with a different feature block, never a different network.  That
is what makes the ablations interpretable: with one hyper-parameter set and one
input interface, the only difference between an arm and its control is the
information in the blocks.

Block inventory (per candidate pose, 20 candidates per case)
-----------------------------------------------------------
========  ======  ===========================================================
block     dims    content
========  ======  ===========================================================
``V``        5    Vina context: z-scored, raw/10, min-shifted, rank, spread
``Q``       27    quantum: 7 legacy columns + 10 raw x 2 contexts
``Ge``     338    element/surface geometry (150 contact histogram + 17
                  scalars + 167 local-z + 4 candidate-consensus)
``Gr``   1,470    residue x receptor-element contact moments (21 x 5 x 7 x 2)
========  ======  ===========================================================

Delivered models
----------------
``VG2QI``  3,899 columns = V(5) + Q(108) + Ge(676) + Gr(2,940) + Q⊗G(170)
    The quantum block is expanded into four transforms (raw, delta-to-best-Vina,
    per-case mean, per-case range) and multiplied by 10 raw quantum channels x
    17 geometry scalars.  The product term is the explicit
    "quantum-conditioned geometry": it lets a tree see how a contact geometry
    changes when the electrostatic environment of that pose changes, which a
    plain concatenation cannot express under a limited split budget.

``VQ_L3``  251 columns = V(5) + Q(108) + Ge_lite(96) + Gr_lite(42)
    Quantum-first re-parameterisation: identical learner, hyper-parameters,
    split and delta anchor; only the geometry blocks are compressed
    deterministically (sums over ligand elements / receptor atom classes and
    pairwise-merged distance shells — no PCA, no fitted basis, no labels).  The
    quantum share rises from 2.8 % to 43 %.

Compression levels
------------------
========  ===========================  ==============================  ======
level     ``Ge``                       ``Gr``                          total
========  ===========================  ==============================  ======
full      676 = 338 x 2 (raw, d-lead)  2,940 = 1,470 x 2                3,616
L1        676 (unchanged)              210 (sum over 7 ligand elements)    886
L2         96                          210                                306
L3         96                           42 (also sum over 5 rec classes)  138
========  ===========================  ==============================  ======
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import paths

#: analogue cut used by the development split's contamination removal (ECFP4)
ANALOG = 0.70

# --------------------------------------------------------------------------- #
# frozen learner
# --------------------------------------------------------------------------- #
#: One hyper-parameter set for every arm; no per-arm search, no test selection.
HYPER = dict(objective='lambdarank', metric='None', learning_rate=0.035,
             num_leaves=63, min_data_in_leaf=100, lambda_l2=5.0,
             feature_fraction=0.85, bagging_fraction=0.85, bagging_freq=1,
             max_bin=63, lambdarank_truncation_level=3, label_gain=[0, 1],
             num_threads=64, verbosity=-1, deterministic=True, force_col_wise=True)
ROUNDS = 1000
SEEDS = (42, 43, 44)
POSES_PER_CASE = 20

#: the eleven ``VG2QI``-family ablation arms
ARMS = ['V', 'VQ', 'VG', 'VGQ', 'VR', 'VRQ', 'VG2', 'VG2Q',
        'VG2Q_shuffle', 'VG2Q_zero', 'VG2QI']
#: the eight slim-geometry arms; ``VQ_L3`` is the delivered one
SLIM_SPECS = {
    'VG_L1': dict(q=None, ge='full', gr='mid'),
    'VQ_L1': dict(q='real', ge='full', gr='mid'),
    'VG_L2': dict(q=None, ge='lite', gr='mid'),
    'VQ_L2': dict(q='real', ge='lite', gr='mid'),
    'VG_L3': dict(q=None, ge='lite', gr='lite'),
    'VQ_L3': dict(q='real', ge='lite', gr='lite'),
    'VQ_L3_shuffle': dict(q='shuffle', ge='lite', gr='lite'),
    'VQ_L3_zero': dict(q='zero', ge='lite', gr='lite'),
}
SLIM_ARMS = list(SLIM_SPECS)

V_DIMS = 5
Q_DIMS = 27 * 4
GE_DIMS = {'full': 676, 'lite': 96}
GR_DIMS = {'mid': 210, 'lite': 42}

#: ``g`` layout: [ log1p(hist 150) | log1p(scalars 17) | local_z(167) | consensus 4 ]
HIST = slice(0, 150)
SCAL = slice(150, 167)
CONS = slice(334, 338)


def sha(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def lgb_params(seed: int) -> dict:
    return dict(HYPER, seed=seed)


# --------------------------------------------------------------------------- #
# tensors
# --------------------------------------------------------------------------- #
class Blocks:
    """``v/q/g/b`` + 1,470-d residue moments + labels, indexed by case position.

    ``prefix=''`` reads the development pool; ``prefix='e2'`` reads the
    E2 round.  ``ids`` fixes the row order, ``pos`` inverts it.
    """

    def __init__(self, root: Path | None = None, prefix: str = ''):
        if root is None:
            root = paths.DEV if prefix == '' else paths.E2
        if prefix == '':
            self.f = np.load(root / 'features_ext.npz')
            self.res = np.load(root / 'residue_g_ext.npz')['g']
            self.y = np.load(root / 'labels_ext.npz')['rmsd']
            self.ids = json.loads((root / 'ids_ext.json').read_text())
        else:
            self.f = np.load(root / f'{prefix}_features.npz')
            self.res = np.load(root / f'{prefix}_residue_g.npz')['g']
            self.y = np.load(root / f'{prefix}_labels.npz')['rmsd']
            self.ids = json.loads((root / f'{prefix}_ids.json').read_text())
        self.pos = {c: i for i, c in enumerate(self.ids)}

    def __len__(self) -> int:
        return len(self.ids)


def _q_parts(q: np.ndarray, lead: np.ndarray, mode: str, n: int,
             seed: int) -> list[np.ndarray]:
    """Four quantum transforms: raw, delta-to-best-Vina, per-case mean, range."""
    if mode == 'zero':                      # capacity control: columns, no info
        z = np.zeros_like(q)
        return [z, z, z, z]
    if mode == 'shuffle':                   # identical columns, Q<->pose link broken
        rng = np.random.default_rng(seed)
        perm = np.stack([rng.permutation(POSES_PER_CASE) for _ in range(n)])
        q = np.take_along_axis(q, perm[:, :, None], axis=1)
    ar = np.arange(n)
    return [q, q - q[ar, lead, None, :],
            np.broadcast_to(q.std(1, keepdims=True), q.shape),
            np.broadcast_to(np.ptp(q, axis=1, keepdims=True), q.shape)]


def _ge_parts(g: np.ndarray, lead: np.ndarray, level: str, n: int) -> list[np.ndarray]:
    poses = g.shape[1]
    if level == 'full':
        ar = np.arange(n)
        return [g, g - g[ar, lead, None, :]]
    h = g[..., HIST].reshape(n, poses, 5, 5, 6)
    merged = np.stack([h[..., 0:2].sum(-1),
                       h[..., 2:4].sum(-1),
                       h[..., 4:6].sum(-1)], axis=-1).reshape(n, poses, 75)
    return [merged, g[..., SCAL], g[..., CONS]]


def _gr_parts(res: np.ndarray, level: str) -> np.ndarray:
    """``res``: (n, P, 1470) = (21 residue, 5 rec class, 7 ligand element, 2 pot)."""
    n, poses = res.shape[0], res.shape[1]
    r = res.reshape(n, poses, 21, 5, 7, 2)
    if level == 'mid':
        return r.sum(axis=4).reshape(n, poses, 210)    # 21 x 5 x 2
    return r.sum(axis=(3, 4)).reshape(n, poses, 42)    # 21 x 2


def matrix(blk: Blocks, arm: str, rows: np.ndarray, seed: int = 42) -> np.ndarray:
    """Build the ``(n_cases, 20, dim)`` tensor for one arm on the given case rows."""
    v = blk.f['v'][rows]
    g = blk.f['g'][rows]
    q = blk.f['q'][rows]
    n = len(rows)
    lead = np.argmin(blk.f['b'][rows], axis=1)
    ar = np.arange(n)

    parts = [v]
    if arm in ('VQ', 'VGQ', 'VRQ', 'VG2Q', 'VG2QI'):
        parts += _q_parts(q, lead, 'real', n, seed)
    elif arm == 'VG2Q_shuffle':
        parts += _q_parts(q, lead, 'shuffle', n, seed)
    elif arm == 'VG2Q_zero':
        parts += _q_parts(q, lead, 'zero', n, seed)

    if arm in ('VG', 'VGQ', 'VG2', 'VG2Q', 'VG2Q_shuffle', 'VG2Q_zero', 'VG2QI'):
        parts += _ge_parts(g, lead, 'full', n)
    if arm in ('VR', 'VRQ', 'VG2', 'VG2Q', 'VG2Q_shuffle', 'VG2Q_zero', 'VG2QI'):
        r = blk.res[rows].astype('f4')
        rz = np.clip((r - r.mean(1, keepdims=True)) /
                     (r.std(1, keepdims=True) + 1e-6), -8, 8)
        parts += [r, rz]
    if arm == 'VG2QI':
        # 10 raw quantum channels x 17 geometry scalars, clipped products.
        qlocal = q[:, :, 7:17]
        geomlocal = g[:, :, 317:334]
        inter = np.clip(qlocal[:, :, :, None] * geomlocal[:, :, None, :], -64, 64)
        parts.append(inter.reshape(n, POSES_PER_CASE, -1))
    return np.concatenate(parts, axis=2).astype('f4')


def dims(arm: str) -> int:
    """Column count of one ``VG2QI``-family arm."""
    d = V_DIMS
    if arm in ('VQ', 'VGQ', 'VRQ', 'VG2Q', 'VG2QI', 'VG2Q_shuffle', 'VG2Q_zero'):
        d += Q_DIMS
    if arm in ('VG', 'VGQ', 'VG2', 'VG2Q', 'VG2Q_shuffle', 'VG2Q_zero', 'VG2QI'):
        d += GE_DIMS['full']
    if arm in ('VR', 'VRQ', 'VG2', 'VG2Q', 'VG2Q_shuffle', 'VG2Q_zero', 'VG2QI'):
        d += 1470 * 2
    if arm == 'VG2QI':
        d += 10 * 17
    return d


def slim_matrix(blk: Blocks, arm: str, rows: np.ndarray, seed: int = 42) -> np.ndarray:
    """``(n_cases, 20, dims)`` tensor for one slim-geometry arm."""
    spec = SLIM_SPECS[arm]
    n = len(rows)
    lead = np.argmin(blk.f['b'][rows], axis=1)
    parts = [blk.f['v'][rows]]
    if spec['q'] is not None:
        parts += _q_parts(blk.f['q'][rows], lead, spec['q'], n, seed)
    parts += _ge_parts(blk.f['g'][rows], lead, spec['ge'], n)
    parts.append(_gr_parts(blk.res[rows].astype('f4'), spec['gr']))
    x = np.concatenate(parts, axis=2).astype('f4')
    assert x.shape[2] == slim_dims(arm), (arm, x.shape, slim_dims(arm))
    return x


def slim_dims(arm: str) -> int:
    spec = SLIM_SPECS[arm]
    d = V_DIMS + GE_DIMS[spec['ge']] + GR_DIMS[spec['gr']]
    if spec['q'] is not None:
        d += Q_DIMS
    return d


def slim_quantum_share(arm: str) -> float:
    """Percent of columns that carry quantum information."""
    return 100.0 * Q_DIMS / slim_dims(arm) if SLIM_SPECS[arm]['q'] is not None else 0.0


def layout(arm: str) -> dict:
    """Column ranges of every block, for the gain decomposition."""
    spec = SLIM_SPECS[arm]
    out, i = {}, 0
    out['V'] = [i, i + V_DIMS]; i += V_DIMS
    if spec['q'] is not None:
        out['Q'] = [i, i + Q_DIMS]; i += Q_DIMS
    out['Ge'] = [i, i + GE_DIMS[spec['ge']]]; i += GE_DIMS[spec['ge']]
    out['Gr'] = [i, i + GR_DIMS[spec['gr']]]; i += GR_DIMS[spec['gr']]
    assert i == slim_dims(arm)
    return out


def full_case_matrix(arm: str, v: np.ndarray, q: np.ndarray, g: np.ndarray,
                     res: np.ndarray, b: np.ndarray, seed: int = 42) -> np.ndarray:
    """Same tensor as ``matrix`` for ONE case with an arbitrary pose count.

    Used by the CASF scorer and by single-case inference, where a case can carry
    fewer than 20 candidates.
    """
    poses = v.shape[0]
    lead = int(np.argmin(b))
    parts = [v]
    if arm in ('VQ', 'VGQ', 'VRQ', 'VG2Q', 'VG2QI'):
        parts += [q, q - q[lead], np.broadcast_to(q.std(0), q.shape),
                  np.broadcast_to(np.ptp(q, axis=0), q.shape)]
    elif arm == 'VG2Q_shuffle':
        rng = np.random.default_rng(seed + poses)
        qs = q[rng.permutation(poses)]
        parts += [qs, qs - qs[lead], np.broadcast_to(qs.std(0), qs.shape),
                  np.broadcast_to(np.ptp(qs, axis=0), qs.shape)]
    elif arm == 'VG2Q_zero':
        z = np.zeros_like(q)
        parts += [z, z, z, z]
    if arm in ('VG', 'VGQ', 'VG2', 'VG2Q', 'VG2Q_shuffle', 'VG2Q_zero', 'VG2QI'):
        parts += [g, g - g[lead]]
    if arm in ('VR', 'VRQ', 'VG2', 'VG2Q', 'VG2Q_shuffle', 'VG2Q_zero', 'VG2QI'):
        r = res.astype('f4')
        rz = np.clip((r - r.mean(0)) / (r.std(0) + 1e-6), -8, 8)
        parts += [r, rz]
    if arm == 'VG2QI':
        qlocal = q[:, 7:17]
        geomlocal = g[:, 317:334]
        inter = np.clip(qlocal[:, :, None] * geomlocal[:, None, :], -64, 64)
        parts.append(inter.reshape(poses, -1))
    x = np.concatenate(parts, axis=1).astype('f4')
    assert x.shape == (poses, dims(arm)), (arm, x.shape, dims(arm))
    return x


def case_matrix(arm: str, v: np.ndarray, q: np.ndarray, g: np.ndarray,
                res: np.ndarray, b: np.ndarray, seed: int = 42) -> np.ndarray:
    """Dispatch to the full or slim single-case builder for ``arm``."""
    if arm in SLIM_SPECS:
        return slim_case_matrix(arm, v, q, g, res, b, seed)
    return full_case_matrix(arm, v, q, g, res, b, seed)


def slim_case_matrix(arm: str, v: np.ndarray, q: np.ndarray, g: np.ndarray,
                     res: np.ndarray, b: np.ndarray, seed: int = 42) -> np.ndarray:
    """Same tensor as ``slim_matrix`` for ONE case with an arbitrary pose count.

    ``v``(P,5) ``q``(P,27) ``g``(P,338) ``res``(P,1470) ``b``(P).  Byte-identical
    to ``slim_matrix`` on the development pool (checked by ``selftest``).
    """
    spec = SLIM_SPECS[arm]
    poses = v.shape[0]
    lead = np.array([int(np.argmin(b))])
    parts = [v[None]]
    if spec['q'] == 'zero':
        z = np.zeros_like(q)
        parts += [z[None], z[None], z[None], z[None]]
    elif spec['q'] is not None:
        qq = q
        if spec['q'] == 'shuffle':
            rng = np.random.default_rng(seed + poses)
            qq = q[rng.permutation(poses)]
        parts += [qq[None], (qq - qq[lead[0]])[None],
                  np.broadcast_to(qq.std(0), (1, poses, qq.shape[1])),
                  np.broadcast_to(np.ptp(qq, axis=0), (1, poses, qq.shape[1]))]
    parts += _ge_parts(g[None], lead, spec['ge'], 1)
    parts.append(_gr_parts(res[None].astype('f4'), spec['gr']))
    x = np.concatenate(parts, axis=2).astype('f4')
    assert x.shape == (1, poses, slim_dims(arm)), (arm, x.shape, slim_dims(arm))
    return x[0]


def selftest(n_cases: int = 5, prefix: str = 'e2') -> None:
    """``case_matrix`` must reproduce ``slim_matrix`` exactly.

    ``prefix='e2'`` (default) uses the frozen E2 tensors shipped with the
    release; ``prefix=''`` uses the development pool, which is not shipped.
    """
    blk = Blocks(prefix='' if prefix == 'dev' else prefix)
    rows = np.arange(n_cases)
    for arm in ('VQ_L3', 'VQ_L3_zero', 'VG_L3'):
        batch = slim_matrix(blk, arm, rows)
        for j, r in enumerate(rows):
            one = case_matrix(arm, blk.f['v'][r], blk.f['q'][r], blk.f['g'][r],
                              blk.res[r], blk.f['b'][r])
            assert np.array_equal(batch[j], one), (arm, r)
        print(f'{arm:<12} case_matrix == slim_matrix on {n_cases} cases', flush=True)
