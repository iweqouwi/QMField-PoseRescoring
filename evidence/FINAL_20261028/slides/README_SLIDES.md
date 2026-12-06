# 量子特征位姿重打分 · 学术汇报 PPT

## 交付文件

| 文件 | 说明 |
|---|---|
| `quantum_pose_rescoring_20261028.pptx` | 18 页，16:9，含逐页讲稿备注（可编辑） |
| `quantum_pose_rescoring_20261028.pdf` | 同版 PDF 预览 |
| `speaker_notes.md` | 与 PPTX 备注同步的纯文本讲稿 |
| `build_deck.py` | 生成 PPTX 的脚本（所有文字、表格、版式） |
| `deck_lib.py` | 版式与字体工具 |
| `make_figures.py` | 生成三张结果图 |
| `assets/` | 图 1–3 的 300 dpi PNG |

## 叙事结构（建议 20 分钟）

| 段落 | 页码 | 内容 | 时间 |
|---|---|---|---|
| 背景 | 1–4 | 对接任务 → 为什么排序难 → 前作 QM/MM 密度资源 | 5 min |
| 方法 | 5–9 | 总览 → ESP → NCI → 密度代理网络 → 排序器 | 7 min |
| 评测 | 10–11 | Top-1 指标 → 四层隔离 E2 | 3 min |
| 结果 | 12–16 | 主结果 → 基线 → GNN 为何失效 → 消融 → 机制与结论 | 5 min |
| 收尾 | 17–18 | 参考文献、致谢 | — |

## 逐页要点

| # | 页面 | 一句话主张 | 关键数字 / 来源 |
|---:|---|---|---|
| 1 | 标题 | 用电子密度特征提升位姿选择 | 89.47% / 69.14% / +7.41 pp |
| 2 | 什么是对接 | 采样 → 打分 → 选择；本文只做重打分 | 成功 = 重原子 RMSD ≤ 2 Å |
| 3 | 为什么难 | 候选池常有正确答案，失败在排序 | Vina：CASF 85.3% → E2 54.6% |
| 4 | 前作 | 48,912 个几何的 QM/MM 密度资源 + 代理模型 | NMAE 0.33–0.38%；ESP r = 0.995 |
| 5 | 方法总览 | 密度 → 量子描述符 → 3,899 维排序器 | 推理不做 QM 计算 |
| 6 | 量子特征 1 | 静电势互补 E_ESP | 300 个表面探针点，未加权 Pearson |
| 7 | 量子特征 2 | NCI 三类接触积分 X/V/Q | A/W/R；4 Å 界面域 |
| 8 | 特征生成 | 等变 NN 替代 QM/MM | r2SCAN-3c 标签；67.6 万点 ≈ 1.1 s |
| 9 | 排序模型 | LightGBM lambdarank，Δ-learning | 6,795 例 × 20 = 135,900 行 |
| 10 | 指标 | 只问 Top-1 是否 ≤ 2 Å | 宏平均 + cluster bootstrap |
| 11 | 泛化集 | 四层隔离拆掉同源/骨架/类似物 | 947 → 605 → 405；314 未曝光 |
| 12 | 主结果 | CASF 第一梯队；E2 远高于 GNN | 255/285；280/405；214/314 |
| 13 | 对比模型 | 三类打分器、期刊与年份 | GNINA 2025；GenScore 2023；RTMScore 2022；PIGNet 2022；PIGNet2 2024；Vina 2010 |
| 14 | GNN 为何弱 | 身份捷径、局部感受野、目标错位 | 7 个 GNN 掉 33–45 pp |
| 15 | 消融 | 增益来自信息，不是容量 | V→V+Q +7.41；shuffle +2.96；zero +3.70 |
| 16 | 机制与结论 | 增益集中在 Vina 排错的案例 | +6.43 vs +0.43 pp；AUC 0.752 |
| 17 | 参考文献 | 数据、基线、泛化性三类 | 16 条 |
| 18 | 致谢 | 一句话总结 + Q&A | — |

## 数字口径（与 `FINAL_REPORT_ZH.md` 一致）

- CASF-2016 docking power L2：285 例 / 58 个蛋白组分簇；候选为官方 decoy 全池，晶体配体不入池。
- E2：405 例 / 358 个 40% 受体簇；其中 314 例从未曝光；每例固定 20 个候选。
- 主结果：CASF 255/285（89.47%）；E2 280/405（69.14%）；未曝光 214/314（68.15%）。
- 量子正交增益：V→V+Q **+7.41 pp**（p = 0.0004）；容量对照 shuffle **+2.96 pp**（p = 0.050）、zero **+3.70 pp**（p = 0.017）。
- 对 GNINA：CASF −0.70 pp（p = 0.86，不可区分）；E2 −6.67 pp（p = 0.009，如实报告落后）。
- 所有预测在读取标签前锁定；基线分数已冻结并附哈希（见 `FINAL_REPORT_ZH.md` §9.1）。

## 设计规范

- 画幅 16:9（13.333 × 7.5 in）；白底。
- 主色：深海军蓝 `#16233A`；强调色：墨绿 `#0F766E`；提示色：琥珀 `#B45309`。
- 中文：Microsoft YaHei；拉丁：Arial；公式：Cambria Math。
- 图表为 300 dpi PNG，轴标签用英文，正文中文；可改 `make_figures.py` 重新生成。
- 所有正文、表格均为可编辑文本；三张图表为图片。

## 重建

```bash
ENV=/root/data-tmp/envs/ppt/bin/python
cd manuscript/current_round_analysis/module_I/FINAL_20261028/slides
$ENV make_figures.py
$ENV build_deck.py
soffice --headless --convert-to pdf --outdir render quantum_pose_rescoring_20261028.pptx
```

## 讲解时需要注意的三点

1. **“量子”指量子化学**（QM/MM 电子密度、静电势、NCI 积分），不是量子计算。
2. **E2 的 405 例包含 91 例曾曝光案例**；主表用 405，稳健性用 314 未曝光子集，两者结论一致。
3. **不主张超过 GNINA**：CASF 上统计不可区分，E2 上仍落后 6.67 pp；本文的主张是“量子特征提供可归因增益，并显著优于 Vina 与 7 个公开 GNN”。

## 主要来源

- `FINAL_REPORT_ZH.md` §2–§5（特征、训练、CASF/E2 结果、机制）
- `PAPER_MODULE_ZH.md`（表 1A/1B 与写作口径）
- `evidence/eval_e2_metrics.json`、`eval_casf_metrics.json`、`eval_e2_baseline_contrasts.json`
- `downstream_pose/DATA_CARD.md`（E_ESP 与 X/V/Q 的定义）
- `02_Article_DOUBLE_BLIND.pdf`（前作资源与基准论文）
