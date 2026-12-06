# 最终归档（2026-10-28）

这是 Module I 的**唯一交付归档**。只有一个模型、两个评测集、一份结果文档
（另附可直接投稿的论文模块）。

| 项 | 内容 |
|---|---|
| 交付模型 | `VG2QI` — **LightGBM 梯度提升树**（`objective=lambdarank`，1000 棵决策树），3,899 维输入。**不是神经网络/MLP** |
| 消融臂 | `V`/`VQ`/`VG`/`VGQ`/`VR`/`VRQ`/`VG2`/`VG2Q`/`VG2Q_shuffle`/`VG2Q_zero`/`VG2QI` 是**同一个排序器换输入的 11 次重训**，名称表示特征块组合，不是不同网络。原理见报告 §2.3–2.6 |
| 评测集 1 | CASF-2016 docking power L2，285 例（公开基准） |
| 评测集 2 | E2 四层隔离泛化集，405 例（自建；其中 314 例从未曝光） |
| 结果 | CASF 255/285（89.47%）；E2 280/405（69.14%） |
| 文档 | [FINAL_REPORT_ZH.md](FINAL_REPORT_ZH.md) |
| 论文模块 | [PAPER_MODULE_ZH.md](PAPER_MODULE_ZH.md)（正文 1 表 + 补充材料 2 表 + 配套文字，不含新数据） |

> **读者常问**：这些是 MLP 吗？—— 不是。全部是梯度提升决策树（GBDT）排序器；
> 论文的贡献是**量子特征块 + 四层隔离评测协议**，不是网络结构。
> 完整解释（为什么选 GBDT 而非 MLP、每个块的精确定义、每个臂的作用、两种容量对照
> 的证伪设计）见 FINAL_REPORT_ZH.md 第 2 章。

## 内容

```
FINAL_20261028/
├── FINAL_REPORT_ZH.md     唯一结果文档（所有表格的唯一来源）
├── PAPER_ZH.md            论文正文素材
├── PAPER_MODULE_ZH.md     论文正文模块（表 1 / 表 S1 / 表 S2 与配套文字）
├── README.md              本文件
├── MANIFEST.json          文件清单 + sha256 + 分类计数
├── MANIFEST.sha256        可直接 `sha256sum -c`
├── build_archive.py       从 expansion 复制证据并记录来源
├── build_manifest.py      对归档内**当前实际文件**重建 SHA（清单权威来源）
├── evidence/              21 个不可变证据文件
└── slides/                幻灯片（PDF / PPTX / 脚本 / 插图 / 演讲稿）
```

清单覆盖归档内**当前存在的全部 45 个文件**，按四类记录：

| 类别 | 数量 | 内容 |
|---|---:|---|
| `report` | 4 | 报告、论文正文、论文模块、本说明 |
| `evidence` | 21 | 评测代码直接产出的不可变产物 |
| `slides` | 13 | 幻灯片 PDF/PPTX、脚本、插图、演讲稿 |
| `provenance` | 7 | 归档填充、清理与回收脚本 |

`MANIFEST.json` 与 `MANIFEST.sha256` 不含自身哈希；`__pycache__` / `*.pyc` 作为解释
器产物排除。**任何文件被改动后必须重跑 `build_manifest.py`**，否则 `sha256sum -c`
会如实报错——这正是归档完整性判据。

`evidence/` 里每个文件都是评测代码直接产出的产物，不是手工转录：

| 文件 | 证明什么 |
|---|---|
| `e2_isolation.json` | 947 候选 → 605 例的四层隔离逐层判据 |
| `e2_cohort_lock.json` | G1/G2 门控规则与成员锁（405 主 / 314 未曝光） |
| `eval_e2_prediction_lock.json` | 预测在任何标签读取之前锁定（`labels_read=false`） |
| `eval_e2_predictions.json` | 被锁定的预测本体 |
| `eval_e2_metrics.json` | E2 全部指标与 11 臂消融 |
| `eval_e2_baseline_contrasts.json` | E2 与 GNINA/Vina/7 个公开 GNN 的配对检验 |
| `eval_e2_slim_metrics.json` | **`VQ_L3`（251 维）**在 E2 405 例上的指标、消融与基线配对检验 |
| `eval_e2_slim_predictions.json` / `eval_e2_slim_prediction_lock.json` | `VQ_L3` 的逐例预测与预测锁 |
| `eval_casf_predictions.json` | CASF L2 逐靶点逐臂预测（锁定内容本体） |
| `eval_casf_slim_metrics.json` | **`VQ_L3`** 在 CASF L2 285 靶点上的指标与配对检验 |
| `eval_casf_slim_predictions.json` | `VQ_L3` 的 CASF L2 逐靶点预测 |
| `casf_rerun_baselines.json` | CASF 上重新打分的 GNINA / IGModel / DeepRMSD 及其配对检验 |
| `eval_casf_metrics.json` / `eval_casf_prediction_lock.json` | CASF 指标与预测锁 |
| `casf_baselines.json` | CASF 与 20 个方法的配对检验 |
| `mechanism.json` | 增益占比 / 秩正交性 / 单描述符 AUC（仅开发集） |
| `stability.json` | 五次独立重划分 |
| `diversity.json` | 配体与口袋覆盖面 |
| `strata_final.json` | 机制分层：量子增益集中在 Vina 排错的位姿池 |
| `near_core_audit.md` | 近核 SAD 路径审计 |

## 复核

证据完整性（不需要重算任何特征）：

```bash
cd manuscript/current_round_analysis/module_I/FINAL_20261028
sha256sum -c MANIFEST.sha256          # 校验现有清单
python3 build_manifest.py --verify-only   # 等价，且逐类汇总
```

清单重建（仅在归档内容**有意**变更后执行）：

```bash
python3 build_manifest.py             # 重算全部哈希、写清单、立即自检
```


指标可复算性（由锁定的预测重算，不触碰特征）：

```bash
cd /root/data-tmp/Project/downstream_pose
export PYTHONPATH="$PWD/src"
PY=/root/data-tmp/envs/qm2mol/bin/python

$PY -m pose_ranker evaluate-e2                  # 应逐字节复现 evidence/eval_e2_metrics.json
$PY -m pose_ranker evaluate-e2 --family slim    # 应逐字节复现 evidence/eval_e2_slim_metrics.json
$PY -m pose_ranker evaluate-casf                # 应逐字节复现 evidence/eval_casf_metrics.json
```

三条链都在 2026-10-30 实测逐字节一致。评测代码已从 `expansion_20261027` 的脚本迁入
`src/pose_ranker/`，脚本副本已移除；`evidence/` 中的产物与打包模块的输出完全一致。

`eval_e2.py evaluate` 只读 `eval_e2/predictions.json` + 成员锁 + 标签；若预测锁或成员锁
被改动，重算结果将与归档副本不一致——这就是本归档的完整性判据。

## 不复现的部分（有意为之）

量子特征与对接位姿的重算需要 4×RTX 6000D 与约 19,500 个位姿任务的 GPU 时间，
不属于"复核"范畴。归档只冻结**结论**与**判定链**，特征本体存放在
`downstream_pose/data/prepared`（已入池，永久）与 `/root/mydataset` 下的张量目录。

## 已废弃、不再报告

- E2 中间分母：132（预跑）、368、399
- 585 例回归基准 422/585
- 489 例自然外测、261 例门控外测
- v15 / v17 / v18 / v19 各轮结果

这些分母的成员曝光状态或候选池定义与最终 405 例不同，**不得与 405 例并列引用**。
其文件已删除（清理日志：`RECLAIMED.json`）。

## 本次清理释放的空间

本地盘 `/root/data-tmp` 从 **338 GB 降到 125 GB**，共释放 **约 226 GB**
（`/root/mydataset` 等 NFS 挂载不占本地盘，永久产物未受影响）。
`module_I` 自身从 33 GB 降到 2.6 GB。

| 层 | 内容 | 释放 |
|---|---|---:|
| A | `runs/…/states_v3_1`（2,824 例 PDBbind 开发集电子态，**0 个** `v3_mine_*`）、`preparation`（AMBER 中间）、`aiqm_v3_data`（旧数据 staging）、`archive/` | 190 GB |
| B | 已废弃模型轮次 v8/v11/v12/v14/v18 与 489/261 外测的中间产物 | 31 GB |
| C | 日志 2,689 个、`__pycache__` 39 个、6 个旧轮次操作快照包 `.payload.tar.gz`、一次性诊断脚本 | 5 GB |

删除前的三项核查（全部通过后才执行）：

1. `states_v3_1` 只含 `v3_pdb_*`（**0 个** `v3_mine_*`），405 例 E2 从不读取它；
2. 特征本体不受影响：`data/prepared/features/**/*.json`（2.3 GB，NFS）保存每个位姿的
   完整描述符载荷，E2 张量保存模型输入块；
3. 保留 `external_revised_rmsd_gated_v1/eligibility.csv` —— 它决定 405 例中哪 91 例曾
   曝光，删除它就无法重建成员锁与披露。

**代价（如实记录）**：如需从零重算特征，须重跑 AMBER 制备与量子管线（约 19,500 个位姿
任务的 GPU 时间）；已发布的特征与张量无需重算。原始输入
（`data/pdb_mined_v1`、`data/pdbbind`、NFS `raw/`）完整保留。

清理后已实测：三条复核链仍逐字节复现（`eval_e2.py evaluate`、
`eval_e2_baseline_contrasts.py`、`eval_casf.py`，外加 `strata_final.py`）。
明细见 `RECLAIMED.json`（第一轮）与 `RECLAIMED_PASS2.json`（第二轮）。

### 清理的一个代价（已在 FINAL_REPORT §9.1 完整披露）

删掉的 `downstream_pose/archive/` 正是 `module_I/` 下 `comparison_20261025`、
`continuation_20261025`、`fair_benchmark_20261025`、`history`、`src` 五个**符号链接**
的目标，因此这些链接现已悬空，**`eval_casf_baselines.py` 与 `e2_baselines.py`
（重新打分）当前不可重跑**——CASF/E2 的基线分数缓存随之一并丢失。

基线对比的**数字本身已冻结**在 `evidence/casf_baselines.json` 与 `eval_e2/scores/`
中并通过 sha256 校验，所有评测与统计链不受影响；但论文的数据可用性声明应写
"基线分数已冻结并附哈希，未提供从零重算脚本"。
补回 GNINA 的 CASF 得分是可行的（官方 decoy 在 `/root/data-tmp/Project/CASF2016_full/
decoys_docking`，gnina 二进制在 `module_F/bin/gnina.1.3`，共 5,700 个位姿），
未在本次清理后执行。

### 清理的一个代价（已在 FINAL_REPORT §9.1 披露）

删掉的 `downstream_pose/archive/` 是 `module_I/` 下 `comparison_20261025` 等五个
目录的符号链接目标。因此 **`eval_casf_baselines.py` 与 `e2_baselines.py`
（重新打分）当前不可重跑**——CASF/E2 的基线分数缓存随之丢失。
基线对比的**数字本身已冻结**在 `evidence/casf_baselines.json` 与
`eval_e2/scores/` 并通过 sha256 校验，所有评测与统计链不受影响；
但论文的数据可用性声明应写“基线分数已冻结，未提供从零重算脚本”。
补回 GNINA 的 CASF 得分是可行的（官方 decoy 与 gnina 二进制均在），未在本次执行。

