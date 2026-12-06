"""Hash the archive as it currently exists and write MANIFEST.json / MANIFEST.sha256.

Why this exists separately from ``build_archive.py``
----------------------------------------------------
``build_archive.py`` *populates* the archive: it copies the evaluation artefacts
out of ``expansion_20261027`` and records where each one came from.  This script
*seals* the archive: it hashes every file that is present **now**, so the
manifest always describes the real bytes on disk rather than the bytes some
earlier run happened to produce.

The two roles were once one script, and the archive drifted: ``README.md`` was
edited after the manifest was written, so ``sha256sum -c`` failed on a file
nobody had touched on purpose.  Splitting the roles means "the archive changed"
and "the manifest is stale" can never be confused again.

Rules
-----
* Every regular file under the archive root is hashed, including the slides and
  the provenance scripts.
* ``MANIFEST.json`` and ``MANIFEST.sha256`` are excluded — a manifest cannot
  contain its own hash.
* ``__pycache__`` and ``*.pyc`` are excluded: they are interpreter artefacts,
  not archive content.
* Paths are relative to the archive root and sorted, so the manifest is stable
  across machines.
* ``MANIFEST.sha256`` is written in ``sha256sum -c`` format, so verification
  needs no code::

      cd FINAL_20261028 && sha256sum -c MANIFEST.sha256

Categories
----------
``report``      the documents the numbers are stated in
``evidence``    the immutable artefacts the evaluation code produced
``slides``      the presentation built from the same evidence
``provenance``  how the archive was built, what was reclaimed, and this script
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent

#: never hashed: the manifest cannot contain itself
SELF = {'MANIFEST.json', 'MANIFEST.sha256'}
#: interpreter artefacts, not archive content
SKIP_DIRS = {'__pycache__', '.ipynb_checkpoints'}
SKIP_SUFFIXES = {'.pyc', '.pyo'}

CATEGORY_BY_PREFIX = (
    ('evidence/', 'evidence'),
    ('slides/', 'slides'),
)

CATEGORY_BY_NAME = {
    'FINAL_REPORT_ZH.md': 'report',
    'PAPER_ZH.md': 'report',
    'PAPER_MODULE_ZH.md': 'report',
    'README.md': 'report',
}

#: what each evidence file proves — carried over from ``build_archive.py``
PROVES = {
    'evidence/e2_isolation.json': '四层隔离证书：947 候选 → 605 例，逐层判据',
    'evidence/e2_cohort_lock.json': 'G1/G2 门控与成员锁：405 主分母 / 314 未曝光',
    'evidence/eval_e2_metrics.json': 'E2 全部指标、消融阶梯与内部对比',
    'evidence/eval_e2_baseline_contrasts.json':
        'E2 与 GNINA/Vina/全部公开 GNN 的配对 cluster bootstrap',
    'evidence/eval_e2_prediction_lock.json': 'E2 预测锁：labels_read=false，n=405',
    'evidence/eval_e2_predictions.json': '逐例逐臂预测（锁定内容本体）',
    'evidence/eval_casf_metrics.json': 'CASF-2016 L2 全部指标与内部对比',
    'evidence/eval_casf_prediction_lock.json': 'CASF 预测锁',
    'evidence/casf_baselines.json': 'CASF 与 20 个方法的配对检验',
    'evidence/mechanism.json': '增益占比 / 秩正交性 / 单描述符 AUC（仅开发集）',
    'evidence/stability.json': '五次独立重划分的稳定性',
    'evidence/diversity.json': '配体与口袋覆盖面审计',
    'evidence/strata_final.json': '机制分层：量子增益集中在 Vina 排错的位姿池（两基准）',
    'evidence/near_core_audit.md': '近核 SAD 路由审计',
    'evidence/eval_casf_slim_metrics.json':
        'VQ_L3（251 维）在 CASF L2 285 靶点上的指标与配对检验',
    'evidence/eval_casf_slim_predictions.json': 'VQ_L3 的 CASF L2 逐靶点预测',
    'evidence/eval_e2_slim_metrics.json':
        'VQ_L3（251 维）在 E2 405 例上的指标、消融与基线配对检验',
    'evidence/eval_e2_slim_predictions.json': 'VQ_L3 的 E2 逐例逐臂预测（锁定内容本体）',
    'evidence/eval_e2_slim_prediction_lock.json': 'VQ_L3 的 E2 预测锁（labels_read=false）',
    'FINAL_REPORT_ZH.md': '技术归档（怎么做的、怎么验的）——所有表格的唯一来源',
    'PAPER_ZH.md': '论文正文素材',
    'PAPER_MODULE_ZH.md': '论文模块：正文 1 表 + 补充材料 2 表与配套文字',
    'README.md': '归档说明与复核步骤',
    'RECLAIMED.json': '第一轮清理释放记录',
    'RECLAIMED_PASS2.json': '第二轮清理释放记录',
    'build_archive.py': '归档填充脚本（从 expansion 复制证据并记录来源）',
    'build_manifest.py': '本脚本：对当前实际文件重建 SHA',
    'cleanup_superseded.py': '作废状态文档的清理脚本',
    'reclaim_disk.py': '磁盘回收脚本',
    'reclaim_residue.py': '残留回收脚本',
    'slides/README_SLIDES.md': '幻灯片说明与重建步骤',
    'slides/speaker_notes.md': '演讲稿',
    'slides/all_text.txt': '幻灯片全文（供检索与校对）',
    'slides/quantum_pose_rescoring_20261028.pdf': '幻灯片 PDF（交付版）',
    'slides/quantum_pose_rescoring_20261028.pptx': '幻灯片 PPTX（可编辑源）',
    'slides/render/quantum_pose_rescoring_20261028.pdf': '幻灯片渲染副本',
    'slides/build_deck.py': '幻灯片构建脚本',
    'slides/deck_lib.py': '幻灯片布局库',
    'slides/make_figures.py': '幻灯片插图脚本',
    'slides/assets/fig_benchmarks.png': '插图：基准对比',
    'slides/assets/fig_ablation.png': '插图：消融',
    'slides/assets/fig_drop.png': '插图：性能落差',
    'slides/render/bbox.xml': '渲染边界框（排版中间产物）',
}

#: where each evidence file came from, when that source still exists
SOURCE_OF = {
    'evidence/e2_isolation.json': 'expansion_20261027/e2_isolation.json',
    'evidence/e2_cohort_lock.json': 'expansion_20261027/e2_cohort_lock.json',
    'evidence/eval_e2_metrics.json': 'expansion_20261027/eval_e2/metrics.json',
    'evidence/eval_e2_baseline_contrasts.json':
        'expansion_20261027/eval_e2/baseline_contrasts.json',
    'evidence/eval_e2_prediction_lock.json':
        'expansion_20261027/eval_e2/prediction_lock.json',
    'evidence/eval_e2_predictions.json': 'expansion_20261027/eval_e2/predictions.json',
    'evidence/eval_casf_metrics.json': 'expansion_20261027/eval_casf/metrics.json',
    'evidence/eval_casf_prediction_lock.json':
        'expansion_20261027/eval_casf/prediction_lock.json',
    'evidence/casf_baselines.json': 'expansion_20261027/stats/casf_baselines.json',
    'evidence/mechanism.json': 'expansion_20261027/mechanism/mechanism.json',
    'evidence/stability.json': 'expansion_20261027/stability/stability.json',
    'evidence/diversity.json': 'expansion_20261027/diversity/diversity.json',
    'evidence/strata_final.json': 'expansion_20261027/strata_final.json',
    'evidence/near_core_audit.md': 'expansion_20261027/AUDIT_NEAR_CORE_ROUTE_ZH.md',
    'evidence/eval_casf_slim_metrics.json': 'expansion_20261027/eval_casf_slim/metrics.json',
    'evidence/eval_casf_slim_predictions.json':
        'expansion_20261027/eval_casf_slim/predictions.json',
    'evidence/eval_e2_slim_metrics.json': 'expansion_20261027/eval_e2_slim/metrics.json',
    'evidence/eval_e2_slim_predictions.json':
        'expansion_20261027/eval_e2_slim/predictions.json',
    'evidence/eval_e2_slim_prediction_lock.json':
        'expansion_20261027/eval_e2_slim/prediction_lock.json',
    'evidence/eval_casf_predictions.json': 'expansion_20261027/eval_casf/predictions.json',
    'evidence/casf_rerun_baselines.json': 'expansion_20261027/eval_casf/baselines.json',
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b''):
            digest.update(chunk)
    return digest.hexdigest()


def category(relative: str) -> str:
    for prefix, name in CATEGORY_BY_PREFIX:
        if relative.startswith(prefix):
            return name
    return CATEGORY_BY_NAME.get(relative, 'provenance')


def walk(root: Path) -> list[str]:
    """Every regular file under ``root`` that belongs in the manifest."""
    out = []
    for path in root.rglob('*'):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(root).as_posix()
        if relative in SELF:
            continue
        if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        if path.suffix in SKIP_SUFFIXES:
            continue
        out.append(relative)
    return sorted(out)


def build(root: Path = HERE, *, check: bool = True) -> dict:
    files = walk(root)
    parent = root.parent
    rows = []
    for relative in files:
        path = root / relative
        source = SOURCE_OF.get(relative)
        row = {
            'file': relative,
            'category': category(relative),
            'sha256': sha(path),
            'bytes': path.stat().st_size,
            'proves': PROVES.get(relative, ''),
        }
        if source and (parent / source).is_file():
            row['source'] = source
            row['source_matches'] = sha(parent / source) == row['sha256']
        rows.append(row)

    by_category: dict[str, list[str]] = {}
    for row in rows:
        by_category.setdefault(row['category'], []).append(row['file'])

    manifest = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'model': 'VG2QI',
        'secondary_model': 'VQ_L3',
        'benchmarks': {'casf2016_l2': 285, 'e2_isolated': 405, 'e2_unseen': 314},
        'report': 'FINAL_REPORT_ZH.md',
        'scope': ('本清单覆盖归档目录内当前存在的全部文件（报告、论文模块、证据、幻灯片、'
                  '来源脚本），不含 MANIFEST 自身与 __pycache__。'),
        'counts': {'files': len(rows),
                   'bytes': sum(r['bytes'] for r in rows),
                   'by_category': {k: len(v) for k, v in sorted(by_category.items())}},
        'files': rows,
    }
    (root / 'MANIFEST.json').write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False))
    (root / 'MANIFEST.sha256').write_text(
        ''.join(f"{r['sha256']}  {r['file']}\n" for r in rows))

    print(f"hashed {len(rows)} files, {manifest['counts']['bytes'] / 1e6:.2f} MB")
    for name, members in sorted(by_category.items()):
        print(f'  {name:<11} {len(members)}')
    stale = [r['file'] for r in rows if r.get('source_matches') is False]
    if stale:
        print(f'\nWARNING: {len(stale)} file(s) differ from their recorded source:')
        for name in stale:
            print('  ', name)
    if check:
        verify(root)
    return manifest


def verify(root: Path = HERE) -> bool:
    """Re-read ``MANIFEST.sha256`` and confirm every file still matches."""
    path = root / 'MANIFEST.sha256'
    if not path.is_file():
        print('no MANIFEST.sha256 to verify')
        return False
    bad = []
    total = 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        expected, relative = line.split('  ', 1)
        total += 1
        target = root / relative
        if not target.is_file():
            bad.append((relative, 'MISSING'))
        elif sha(target) != expected:
            bad.append((relative, 'CHANGED'))
    if bad:
        print(f'\nFAILED: {len(bad)}/{total} file(s) do not match')
        for name, why in bad:
            print(f'  {why:<8} {name}')
        return False
    print(f'\nOK: {total} files match MANIFEST.sha256')
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE)
    parser.add_argument('--no-check', action='store_true',
                        help='write the manifest without verifying it afterwards')
    parser.add_argument('--verify-only', action='store_true',
                        help='only verify the existing manifest')
    args = parser.parse_args(argv)
    if args.verify_only:
        return 0 if verify(args.root) else 1
    build(args.root, check=not args.no_check)
    return 0


if __name__ == '__main__':
    sys.exit(main())
