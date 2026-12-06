# QMField-PoseRescoring（中文说明）

本仓库是投稿 **“Rapid QM/MM electron density prediction for protein–ligand
interfaces and pose rescoring”**（*Bioinformatics*，Original Paper，R2）中
**位姿重打分**部分的代码、权重与冻结证据。电子结构/密度预测部分见
[`PLSurfaceStage1_review_release_v1`](https://github.com/iweqouwi/PLSurfaceStage1_review_release_v1)，数据集见
[doi:10.5281/zenodo.22144811](https://doi.org/10.5281/zenodo.22144811)。

## 内容

- `src/pose_ranker/`：特征块、冻结学习器、E2/CASF 评测、基线层、单例推理；
- `models/`：`VG2QI`（3,899 维）与 `VQ_L3`（251 维）各三个 seed 的 LightGBM 权重；
- `data/e2/`：E2 四层隔离泛化集（405 例）张量、成员锁、预测与指标；
- `data/casf/`：CASF-2016 docking power L2（285 靶点）投影锁、官方 RMSD 池、folds；
- `data/baselines/`：全部公开基线在同一候选池上的逐位姿分数；
- `evidence/FINAL_20261028/`：不可变证据归档（含其自身 `MANIFEST.sha256`）。

## 复现

```bash
pip install -r requirements.txt
bash scripts/reproduce_all.sh     # 四张表逐字节复现
bash scripts/verify_release.sh    # 清单、锁、cohort、张量、基线完整性
```

预期结果：E2 405 上 `VG2QI` 280/405（69.14 %）、`VQ_L3` 284/405（70.12 %）；
CASF L2 285 上 `VG2QI` 255/285（89.47 %）、`VQ_L3` 248/285（87.02 %）。

## 未包含

开发集张量（342 MB，单文件 277 MB 超过 GitHub 限制）、制备好的 QM/MM 数据池、
密度/特征生成管线、第三方基线代码与权重。它们分别位于 Zenodo 数据集、
`PLSurfaceStage1` 发布或各自上游项目；详见 `docs/REPRODUCIBILITY.md`。

## 文档

英文文档是评审主文档：`README.md`、`docs/PROTOCOL.md`、`docs/DATA.md`、
`docs/REPRODUCIBILITY.md`、`docs/MODEL_CARD.md`。中文结果报告保存在
`evidence/FINAL_20261028/FINAL_REPORT_ZH.md`。

联系：20240861@fyust.edu.cn, zhangtianying@xmu.edu.cn, xrliu@xmu.edu.cn。
