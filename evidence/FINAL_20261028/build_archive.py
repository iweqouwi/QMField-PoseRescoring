"""Populate the final archive: copy evidence out of ``expansion_20261027``.

The archive is an immutable snapshot of the numbers the report states.  This
script copies (never moves) the four locks, all metrics and the audits, then
hands the manifest over to :mod:`build_manifest`, which hashes **whatever is
actually on disk**.  Nothing here recomputes a metric: the files are the
artefacts the evaluation code already produced, and the report's tables are
transcribed from them.

Two roles, deliberately separated
---------------------------------
``build_archive.py``  *populates*: copy the artefacts, remember where each came from.
``build_manifest.py`` *seals*: hash the current tree, write ``MANIFEST.*``.

They used to be one script, and the archive drifted — a document was edited after
the manifest was written, so ``sha256sum -c`` failed on a file nobody had changed
on purpose.  With the roles split, "the archive changed" and "the manifest is
stale" can no longer be confused.

Usage::

    python3 build_archive.py      # copy evidence, then reseal the manifest
    python3 build_manifest.py     # reseal only (no copying)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "expansion_20261027"
ARCH = HERE
EV = ARCH / "evidence"

# (source, destination name, what it proves)
EVIDENCE = [
    (EXP / "e2_isolation.json", "e2_isolation.json",
     "四层隔离证书：947 候选 -> 605 例，逐层判据"),
    (EXP / "e2_cohort_lock.json", "e2_cohort_lock.json",
     "G1/G2 门控与成员锁：405 主分母 / 314 未曝光"),
    (EXP / "eval_e2" / "metrics.json", "eval_e2_metrics.json",
     "E2 全部指标、消融阶梯与内部对比"),
    (EXP / "eval_e2" / "baseline_contrasts.json", "eval_e2_baseline_contrasts.json",
     "E2 与 GNINA/Vina/全部公开 GNN 的配对 cluster bootstrap"),
    (EXP / "eval_e2" / "prediction_lock.json", "eval_e2_prediction_lock.json",
     "预测锁：labels_read=false，n=405"),
    (EXP / "eval_e2" / "predictions.json", "eval_e2_predictions.json",
     "逐例逐臂预测（锁定内容本体）"),
    (EXP / "eval_casf" / "metrics.json", "eval_casf_metrics.json",
     "CASF-2016 L2 全部指标与内部对比"),
    (EXP / "eval_casf" / "prediction_lock.json", "eval_casf_prediction_lock.json",
     "CASF 预测锁"),
    (EXP / "stats" / "casf_baselines.json", "casf_baselines.json",
     "CASF 与 20 个方法的配对检验"),
    (EXP / "mechanism" / "mechanism.json", "mechanism.json",
     "增益占比 / 秩正交性 / 单描述符 AUC（仅开发集）"),
    (EXP / "stability" / "stability.json", "stability.json",
     "五次独立重划分的稳定性"),
    (EXP / "diversity" / "diversity.json", "diversity.json",
     "配体与口袋覆盖面审计"),
    (EXP / "strata_final.json", "strata_final.json",
     "机制分层：量子增益集中在 Vina 排错的位姿池（两基准）"),
    (EXP / "AUDIT_NEAR_CORE_ROUTE_ZH.md", "near_core_audit.md",
     "近核 SAD 路由审计"),
    (EXP / "eval_e2_slim" / "metrics.json", "eval_e2_slim_metrics.json",
     "VQ_L3 在 E2 405 例上的指标、消融与基线配对检验"),
    (EXP / "eval_e2_slim" / "predictions.json", "eval_e2_slim_predictions.json",
     "VQ_L3 的 E2 逐例逐臂预测（锁定内容本体）"),
    (EXP / "eval_e2_slim" / "prediction_lock.json",
     "eval_e2_slim_prediction_lock.json", "VQ_L3 的 E2 预测锁"),
    (EXP / "eval_casf" / "predictions.json", "eval_casf_predictions.json",
     "CASF L2 逐靶点逐臂预测（锁定内容本体）"),
    (EXP / "eval_casf" / "baselines.json", "casf_rerun_baselines.json",
     "CASF 上重新打分的三个公开基线（GNINA / IGModel / DeepRMSD）与配对检验"),
    (EXP / "eval_casf_slim" / "metrics.json", "eval_casf_slim_metrics.json",
     "VQ_L3 在 CASF L2 285 靶点上的指标与配对检验"),
    (EXP / "eval_casf_slim" / "predictions.json", "eval_casf_slim_predictions.json",
     "VQ_L3 的 CASF L2 逐靶点预测"),
]


def main() -> None:
    EV.mkdir(parents=True, exist_ok=True)
    copied, missing = 0, []
    for src, name, _why in EVIDENCE:
        if not src.is_file():
            missing.append(str(src))
            continue
        shutil.copy2(src, EV / name)
        copied += 1
    print(f"copied {copied} evidence files | missing {len(missing)}")
    for path in missing:
        print("  MISSING", path)

    # The manifest is owned by build_manifest.py: one authority for the hashes.
    sys.path.insert(0, str(ARCH))
    import build_manifest  # noqa: PLC0415 - local script, imported on purpose
    build_manifest.build(ARCH)


if __name__ == "__main__":
    main()

