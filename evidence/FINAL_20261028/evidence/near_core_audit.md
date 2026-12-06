# 推理管线近核数值安全检查（2026-10-28）

> 对象：`downstream_pose` 量子特征推理（NCI 描述符 X_A/X_W/X_R… 与 ESP）
> 参照标准：`PLSurfaceStage1_review_release_v1/experiments/element_routed_safety_valve`
> 结论：**近核 SAD/pro-molecular 路由确实存在且已正确加载，但在本项目的真实探针网格上几乎不生效；
> 真正的数值风险在路由窗口之外（密度软饱和），此前未被记录。**

---

## 1. 生产推理链路（逐层核实）

| 环节 | 实现 | 是否经过近核路由 |
|---|---|---|
| 密度模型 | `StrictDensityModel`（`src/surface_esp/density_source.py`） | ✅ |
| config | `configs/release/wb97xd4/painn_density.yaml`，`probe_readout.element_physics_trust_router.enabled: true`，`config_path: configs/release/policies/wb97xd4.json` | ✅ |
| checkpoint | `models/wb97xd4_painn_density_archive/checkpoint.pt` | ✅ |
| 路由模块 | `probe_readout` → `ElementPhysicsTrustRouter` | ✅ |
| 张量装载 | checkpoint 123 个张量 / 模型 123 个 / 载入 123 个；`deployment_router_keys_skipped = 0`（**router 的 13 个 buffer 真实匹配载入，不是被 permit 跳过的缺失**） | ✅ |
| 密度出口 | `predict_density` 优先取 `public_rho`（= 路由后密度），否则 `exp(clamp(log_rho,-20,7))` | ✅ |
| NCI 出口 | `IGMHInferenceEngine.predict_grid` 第 360 行同样优先取 `public_rho`，并注明"已包含物理核心、C² transition 和外部数值边界" | ✅ |
| ESP 出口 | `nn_esp` 由 `build_quadrature` 的 `raw_rho_au` 与 `electron_source_charges` 构成，源自同一 `predict_density` | ✅ |
| 化学域 | `registry.supported_domain.atomic_numbers = [1,6,7,8,9,15,16,17,35,53]` 与 router 元素表**完全一致**，不会因未知元素触发硬失败 | ✅ |

### 路由边界（从生产 checkpoint 读出，非文档抄录）

| Z | 元素 | vdW (Å) | a_Z (Å) | b_Z (Å) | log 残差阈值 inner/outer |
|--:|---|--:|--:|--:|--:|
| 1 | H | 1.20 | 0.120 | 0.144 | 1.0 / 2.0 |
| 6 | C | 1.70 | 0.119 | 0.153 | 0.0 / 1.0 |
| 7 | N | 1.55 | 0.132 | 0.171 | 0.0 / 1.0 |
| 8 | O | 1.52 | 0.084 | 0.137 | 0.0 / 1.0 |
| 9 | F | 1.47 | 0.103 | 0.176 | 0.0 / 1.0 |
| 15 | P | 1.80 | 0.360 | 0.396 | 0.0 / 1.0 |
| 16 | S | 1.80 | 0.369 | 0.414 | 0.0 / 1.0 |
| 17 | Cl | 1.75 | 0.359 | 0.438 | 0.0 / 1.0 |
| 35 | Br | 1.85 | 0.500 | 0.592 | 0.0 / 1.0 |
| 53 | I | 1.98 | 0.673 | 0.871 | 0.0 / 1.0 |

行为（`physics_trust_router._route_one_system`）：
- $r \le a_Z$：**纯物理先验**（方法匹配 pro-atom / 校准 promolecular，即 SAD 类密度）
- $a_Z < r < b_Z$：五阶 smootherstep C² 混合
- $r \ge b_Z$：**网络值原样**，仅经 `_soft_bounded_density(upper=7.0)` 软上界
- 任意半径 nonfinite：**无条件**替换为物理先验（仅限 supported 元素）

### 实测验证（合成单原子扫描）

| 探针位置 | 输入 raw log ρ | 输出 public ρ | 说明 |
|---|---:|---:|---|
| C 核上 (0 Å) | −3.0 | **121.97** | 纯先验接管 |
| C 0.119 Å (=a_Z) | −3.0 | 9.15 | 过渡区起点 |
| C 0.145 Å | −3.0 | 5.33 | 过渡区 |
| C ≥0.162 Å | −3.0 | 0.0498 | 恢复网络值 |
| C 0.162 Å | **+8.0** | **1092** | 网络荒谬值被软上界压到 exp(7)，**未被近核先验替换** |

---

## 2. 在真实 NCI 探针网格上的覆盖（关键发现）

从已发布的量子场归档抽样（`fields/nci/*/*/manifest.json`，只读）：

| 量 | 值 |
|---|---:|
| 抽样位姿 | 12（探针覆盖审计）/ 51（支持集审计） |
| NCI 探针点 | 2,732,128 |
| **落在近核路由窗口内 (r < b_Z)** | **16（0.00059%）** |
| 其中落在纯先验核心 (r ≤ a_Z) | 5 |
| 被路由的元素 | 仅 H |
| 最近核距离 min / p0.01 / p1 / 中位 | 0.083 / 0.264 / 0.660 / 1.694 Å |
| r < 0.5 Å 的探针 | 7,076 |
| r < 1.0 Å 的探针 | 193,530 |
| ρ 中位数 | 0.0011 au（合理 NCI 量级） |
| ρ p99.9 = ρ max | **1096.633 = exp(7)** |

**因此：近核 SAD 路由在本项目的 NCI 特征计算中实质未参与**（0.0006%），
因为探针到最近原子核的中位距离是 1.69 Å，远大于所有元素的 b_Z（最大 I 也只有 0.87 Å）。

---

## 3. 真正的数值风险：路由窗口之外的密度软饱和

| 量 | 值 |
|---|---:|
| 抽样位姿 / 探针 | 51 / 1,593,510 |
| NCI 支持集（ρ≥3e-5 ∧ d_lig≤4 Å ∧ d_pocket≤4 Å） | 1,354,040 |
| **被软上界压到 exp(7) 的探针** | **148,379（全部探针 9.31%）** |
| **占 NCI 支持集** | **10.96%** |
| 这些饱和点的最近核距离 | min 0.179 / **p1 0.675** / **中位 1.58** / p99 3.12 / max 3.92 Å |

`_soft_bounded_density` 是软上界：
$$\log\rho_{\text{pub}} = 7 - 0.25\,\mathrm{softplus}\!\left(\frac{7-\log\rho}{0.25}\right)$$
当网络给出 $\log\rho \gg 7$ 时，public 密度逼近 $e^7 = 1096.6\ \mathrm{au}$ 但不超过。

**物理上 1.58 Å 处的分子内密度应为 0.1–1 au 量级，1096 au 高估约 3 个数量级。**
这类饱和点遍布分子内部（中位最近核 1.58 Å），远超任何元素的路由窗口，
所以既不被近核先验接管，也不会被判为 non-finite。

**后果**：约 11% 的 NCI 支持集贡献来自被截断的密度，X_A / X_W / X_R / V_X_* 的
动态范围被压缩。这与"量子特征有效但增益被稀释（2.9% 列仅 15.2% 分裂增益）"
的观察方向一致，是最可能的解释之一。

---

## 4. 第二层回退（non-finite 触发）

| 机制 | 位置 | 现状 |
|---|---|---|
| 逐点 promolecular 修复 | `poseops/nci_fallback.repair()` | 仅在 `POSEOPS_NCI_FALLBACK=promolecular_v1` 时从头启用（当前**未设**） |
| 失败后整位姿重算 + 逐点修复 | `poseops/production/router.RoutedBackend._recover_nonfinite` | 生产设 `POSEOPS_NCI_FALLBACK_POSE=promolecular_v1`，**已启用** |
| 触发条件 | 位姿 FAILED 且 reason 含 `non-finite rho/gradient/sign_logit` | 保守（CUDA/ESP-DNN/graph/identity 失败一律不修复） |
| 覆盖上限 | 0.1% 点 / 1% 描述符贡献 | 超出即整例 FAILED（不是静默降级） |
| 本次审计 | 51 位姿 | nonfinite = **0**（该层未触发） |

所以 `non-finite` 有兜底，**"有限但饱和"没有兜底** —— 这是本文档记录的主要缺口。

---

## 5. 影响判断与建议

### 为什么当前结果仍然自洽
训练、CASF、外测、E2 全部使用同一 `public_rho` 口径，因此下游模型学到的映射与
推理时的数值行为一致。饱和点属于**同分布的数值特征**，不构成训练/推理不一致。
但它限制了量子描述符的物理保真度与外推能力，应在论文中如实披露。

### 若要收紧（属于新版本，必须重算特征并重训）
1. **密度合理性软钳制**：对 $r > b_Z$ 的点，用同一 `PromolecularField` 的
   $\rho_{\text{pro}}(r)$ 给上界 $k\cdot\rho_{\text{pro}}$（$k\approx 3\text{–}10$），
   超出则按比例软压。窗口外也有物理锚点，且不引入标签。
2. **扩大路由窗口**：把 $b_Z$ 提到 0.3–0.5 $r_{\text{norm}}$（C 0.5–0.85 Å），
   代价是更多点使用先验，需重新验证密度精度。
3. **描述符层降权**：对饱和点在 X_* 积分中给 0 权重，并在
   `nci_fallback` 审计里新增 `saturated_fraction` 指标（当前没有该指标）。
4. **不要**把饱和点当作 non-finite 走整位姿 promolecular 回退：那会丢掉有效的
   价电子区域信号。

以上任一项都会改变特征定义，必须冻结新版本号、重算全库特征、重训模型、
重新评测 CASF/585/E2，**不能与本文档之前的结果混报**。

---

## 6. 复现

```bash
cd manuscript/current_round_analysis/module_I/expansion_20261027
PY=/root/data-tmp/envs/qm2mol/bin/python
$PY audit_near_core_route.py        # 路由是否挂载 + 边界（读生产 checkpoint）
$PY audit_near_core_probes.py       # 真实 NCI 探针的近核窗口覆盖率
$PY audit_capped_support.py         # 密度饱和点是否进入描述符支持集
```

产物：`audit_near_core_route.json`、`audit_near_core_probes.json`、
`audit_capped_support.json`、`logs/near_core_*.log`。
