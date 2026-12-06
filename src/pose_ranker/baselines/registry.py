"""Authoritative catalogue of every baseline the project compares against.

A **baseline** is any method that ranks the same candidate poses without using
this project's quantum features.  Three distinct roles matter and must never be
conflated:

``reference``
    Vina.  It is not a competitor to beat but the *anchor*: every arm learns a
    residual on top of ``-z(Vina)``, and "does the model beat docking?" is the
    first question any reviewer asks.

``public``
    Published learners re-run here on the identical candidate pool (GNINA,
    IGModel, GenScore, RTMScore, PIGNet, DeepRMSD).  Because the pool is
    identical, every comparison is *paired* per case and the resampling unit is
    the receptor cluster.

``local``
    Our own ablation arms.  They are catalogued here too because a contrast is
    always "arm vs something", and the reference arm must be nameable.

Why a registry instead of ad-hoc loaders
----------------------------------------
The baseline score caches were produced by six different adapters and landed in
three different JSON shapes.  Every consumer used to re-implement the parsing,
so a fix in one place silently left another reading scores with the wrong sign.
:data:`BASELINES` is now the only place that knows

* which file family holds a score,
* the exact key inside it,
* and whether **higher or lower** means "better".

Sign errors are the one bug that produces a plausible-looking number, so the
direction is data, not code.

Cohort
------
``e2_405``
    The four-layer isolated generalisation cohort (405 cases, 314 never seen).
    This is the **only** reported evaluation set.  Earlier rounds (a 585-case
    public-clean benchmark and CASF-2016 L2) have been retired; their scores,
    code and reporting are gone, so no number here is drawn from them.

Availability
------------
:data:`RERUN` records, per baseline, whether the code and checkpoint needed to
*rescore* still exist.  This is deliberately separate from "do we have cached
scores": the cached numbers are frozen evidence and stay valid forever, but a
new cohort needs a working scorer, and pretending otherwise is how a paper ends
up with an unreproducible table.
"""
from __future__ import annotations

from dataclasses import dataclass, field

#: the two reported evaluation sets
E2 = ('e2_405',)
CASF = ('casf_l2',)
BOTH = ('casf_l2', 'e2_405')
COHORTS = BOTH

COHORT_LABELS = {
    'casf_l2': 'CASF-2016 docking power L2 (285 public targets)',
    'e2_405': 'E2 four-layer isolated cohort (405 cases / 314 never seen)',
}

COHORT_SIZES = {'casf_l2': 285, 'e2_405': 405}

#: higher-is-better multiplier applied to every raw score
HIGHER_IS_BETTER = +1
LOWER_IS_BETTER = -1


@dataclass(frozen=True)
class Baseline:
    """One comparable method.

    ``family``
        directory name inside a cohort's score cache; ``None`` when the score is
        not read from cache (Vina comes from the model input tensor).
    ``score_key``
        dict key inside the cached JSON, or the per-pose record key when the
        cache is a list of records.  ``None`` for Vina.
    ``direction``
        :data:`HIGHER_IS_BETTER` or :data:`LOWER_IS_BETTER`.
    ``cohorts``
        cohorts where cached scores actually exist for this method.
    """

    key: str
    label: str
    role: str
    family: str | None
    score_key: str | None
    direction: int
    cohorts: tuple[str, ...]
    training_data: str = ''
    note: str = ''
    extras: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_reference(self) -> bool:
        return self.role == 'reference'


# --------------------------------------------------------------------------- #
# the catalogue
# --------------------------------------------------------------------------- #

BASELINES: dict[str, Baseline] = {b.key: b for b in (
    Baseline('vina', 'Vina', 'reference', None, None, HIGHER_IS_BETTER,
             E2,
             training_data='—',
             note='候选生成分数，取自模型输入张量的 -b 通道（与所有臂共享同一 '
                  'init_score 锚点）'),

    Baseline('gnina', 'GNINA 1.3 CNNscore', 'public', 'gnina', 'cnn_score',
             HIGHER_IS_BETTER, BOTH,
             training_data='PDBbind refined v2019 (CrossDocked2020 v1.3)',
             note='官方二进制 --score_only --cnn_scoring rescore；不做对接、不做最小化',
             extras=('gnina_vina', 'cnn_affinity', 'cnn_variance')),

    Baseline('igmodel_rmsd', 'IGModel RMSD', 'public', 'igmodel', 'IGModel_rmsd',
             LOWER_IS_BETTER, BOTH,
             training_data='PDBbind v2020 general',
             note='官方 checkpoint；输出预测 RMSD，越低越好。泄漏审计见 '
                  'gnina_leakage_audit'),
    Baseline('igmodel_pkd', 'IGModel pKd', 'public', 'igmodel', 'IGModel_pkd',
             HIGHER_IS_BETTER, BOTH,
             training_data='PDBbind v2020 general',
             note='同一 checkpoint 的亲和力头，仅作次要核对'),

    Baseline('genscore_single', 'GenScore single', 'public', 'genscore',
             'GenScore_GT_0.0_single', HIGHER_IS_BETTER, BOTH,
             training_data='PDBbind refined v2020',
             note='官方权重，单模型'),
    Baseline('genscore_ensemble', 'GenScore ensemble (3)', 'public', 'genscore',
             'GenScore_GT_0.0_ensemble', HIGHER_IS_BETTER, BOTH,
             training_data='PDBbind refined v2020',
             note='官方权重，3 个 seed 集成'),

    Baseline('rtm_single', 'RTMScore single', 'public', 'rtm', 'RTMScore_single',
             HIGHER_IS_BETTER, BOTH,
             training_data='PDBbind refined v2020',
             note='官方权重，单模型'),
    Baseline('rtm_ensemble', 'RTMScore ensemble (3)', 'public', 'rtm',
             'RTMScore_ensemble', HIGHER_IS_BETTER, BOTH,
             training_data='PDBbind refined v2020',
             note='官方权重，3 个 seed 集成'),

    Baseline('pignet_single', 'PIGNet single', 'public', 'pignet', 'PIGNet_single',
             HIGHER_IS_BETTER, BOTH,
             training_data='PDBbind refined v2019',
             note='官方权重，单模型，score-only'),
    Baseline('pignet2_single', 'PIGNet2 single', 'public', 'pignet',
             'PIGNet2_single', HIGHER_IS_BETTER, BOTH,
             training_data='PDBbind refined v2020',
             note='官方权重，单模型，score-only'),
    Baseline('pignet2_ensemble', 'PIGNet2 ensemble (4)', 'public', 'pignet',
             'PIGNet2_ensemble', HIGHER_IS_BETTER, BOTH,
             training_data='PDBbind refined v2020',
             note='官方权重，4 个 seed 集成'),

    Baseline('deeprmsd_vina', 'DeepRMSD + Vina (50/50)', 'public', 'deeprmsd',
             'combined', LOWER_IS_BETTER, BOTH,
             training_data='PDBbind refined v2019（官方 encoder）',
             note='优化框架的评分半边：combined = 0.5×(预测 RMSD + Vina 相互作用能)',
             extras=('pred_rmsd', 'inter_vina')),
)}

#: the eleven own arms, so a contrast can name any reference arm
LOCAL_ARMS = ('V', 'VQ', 'VG', 'VGQ', 'VR', 'VRQ', 'VG2', 'VG2Q',
              'VG2Q_shuffle', 'VG2Q_zero', 'VG2QI')
SLIM_ARMS = ('VG_L1', 'VQ_L1', 'VG_L2', 'VQ_L2', 'VG_L3', 'VQ_L3',
             'VQ_L3_shuffle', 'VQ_L3_zero')

#: delivered model, used as the default reference for public-baseline contrasts
DELIVERED = 'VG2QI'

#: clustering unit used by the paired bootstrap (receptors repeat across cases)
UNITS = {'casf_l2': 'protein_component', 'e2_405': 'receptor_40pct_cluster'}


# --------------------------------------------------------------------------- #
# can a baseline still be RE-SCORED (as opposed to merely re-read from cache)?
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Rerun:
    """Whether a fresh scoring run is possible, and what it needs."""

    key: str
    runnable: bool
    entry_point: str
    needs: str
    status: str


RERUN: dict[str, Rerun] = {r.key: r for r in (
    Rerun('vina', True, 'pose_ranker.baselines.score_vina',
          '数据池 poses.csv 的 vina_unified 列',
          '可用：Vina 分数是池内既有列，无需重算'),
    Rerun('gnina', True, 'pose_ranker.baselines.gnina.score_cohort',
          'module_F/bin/gnina.1.3 + 候选位姿 SDF + 受体 PDBQT',
          '可用：两个基准均已实测重打分（score-only，不做对接）'),
    Rerun('igmodel_rmsd', True, 'pose_ranker.baselines.igmodel.score_cohort',
          'IGModel checkout + a dedicated dgl 2.2.1 environment（见 POSE_RANKER_IGMODEL*）',
          '可用：两个基准均已实测重打分（CPU，子进程隔离 torch 版本）'),
    Rerun('igmodel_pkd', True, 'pose_ranker.baselines.igmodel.score_cohort',
          '同上', '可用：与 RMSD 头同一次前向'),
    Rerun('genscore_single', False, '—',
          'official GenScore checkpoint + score_genscore adapter + deps',
          '不可用：adapter/deps/官方权重随退役的 comparison_20261025 一起丢失；'
          '405 例缓存分数已冻结保留'),
    Rerun('genscore_ensemble', False, '—',
          '同上 ×3 seeds', '不可用：同上'),
    Rerun('rtm_single', False, '—',
          'official RTMScore checkpoint + score_rtm adapter + deps',
          '不可用：同上'),
    Rerun('rtm_ensemble', False, '—',
          '同上 ×3 seeds', '不可用：同上'),
    Rerun('pignet_single', False, '—',
          'official PIGNet checkpoint + score_pignet adapter + deps',
          '不可用：同上'),
    Rerun('pignet2_single', False, '—',
          'official PIGNet2 checkpoint + adapter + deps', '不可用：同上'),
    Rerun('pignet2_ensemble', False, '—',
          '同上 ×4 seeds', '不可用：同上'),
    Rerun('deeprmsd_vina', True, 'pose_ranker.baselines.deeprmsd.score_cohort',
          'tools/competitors/DeepRMSD-Vina_Optimization-master '
          '(scoring/scripts/run.py + models/bestmodel_cpu.pth) + Meeko',
          '可用：上游仓库与官方 checkpoint 已重新取得并入库；'
          '每例 PDBQT 由 Meeko 从冻结的位姿 SDF 重建（含 AutoDock 扭转树）'),
)}


def labels(cohort: str | None = None) -> list[str]:
    """Baseline labels, optionally restricted to one cohort."""
    out = []
    for baseline in BASELINES.values():
        if cohort and cohort not in baseline.cohorts:
            continue
        out.append(baseline.label)
    return out


def by_label(label: str) -> Baseline:
    for baseline in BASELINES.values():
        if baseline.label == label:
            return baseline
    raise KeyError(f'unknown baseline label: {label!r}')


def public_for(cohort: str) -> list[Baseline]:
    """Public learners with cached scores for ``cohort``."""
    return [b for b in BASELINES.values()
            if b.role == 'public' and cohort in b.cohorts]


def availability(cohort: str) -> dict[str, dict]:
    """Per-baseline cache + rerun status for one cohort."""
    from .paths import cache_family

    out = {}
    for baseline in BASELINES.values():
        if cohort not in baseline.cohorts:
            continue
        cached = cache_family(cohort, baseline.family) if baseline.family else None
        out[baseline.key] = dict(
            label=baseline.label,
            role=baseline.role,
            direction='higher' if baseline.direction > 0 else 'lower',
            cached_files=len(list(cached.glob('*.json'))) if cached and cached.is_dir() else 0,
            runnable=RERUN[baseline.key].runnable,
            entry_point=RERUN[baseline.key].entry_point,
            status=RERUN[baseline.key].status,
        )
    return out
