# 规格契约 · `leasing_rec_feats`

## 1. 模块输入输出与 DAG 依赖边界

1. `fleet_wire_decoder` → 无业务依赖。输入 `RawTelemetryPacket`，输出 `DecodedTelemetryFrame`（含物理单位换算后数值、UTC 时间戳与退化原因码）。
2. `rig_schema_registry` → 依赖 `core.lease_wal`。管理 `RigFeatureSchema` 版本状态机（`DRAFT -> STAGED -> ACTIVE -> RETIRED`）、半开 UTC 生效区间 `[effective_from, effective_to)` 及 CAS `lock_version`。
3. `bucket_compat_shim` → 依赖 `fleet_wire_decoder.contracts` 与 `rig_schema_registry.contracts`。执行分段重叠质量映射矩阵与因果 OOF 分位数拟合，输出 `AlignedBucketFeature`。
4. `telemetry_drift_gate` → 依赖 `fleet_wire_decoder.contracts`、`rig_schema_registry.contracts`、`bucket_compat_shim.contracts`。提供 `WelfordRunningStats`、`FeatureDriftMetrics` 与冻结基线 `TelemetryGateDecision`。
5. `region_prior_bank` → 依赖 `core.lease_wal`、`fleet_wire_decoder.contracts`、`telemetry_drift_gate.contracts`。维护 5 层区域机型先验并输出 `BackfilledFeatureFrame`。
6. `digest_feat_cache` → 依赖 `core.lease_wal` 及 M2–M5 的 `contracts`。校验计算图 DAG 无环并以 `SHA-256` 配置摘要绑定缓存。
7. `lease_lineage_store` → 依赖 `core.lease_wal` 及 M1–M6 的公开门面。负责 WAL 血缘落盘与 `batch=1` vs 混合批不变量审计。

## 2. 核心数学与数值容限

- **分箱质量守恒**：跨版本重叠矩阵 $M_{ij} = \frac{|[s_i, s_{i+1}) \cap [d_j, d_{j+1})|}{s_{i+1} - s_i}$（越界尾段分别归并首尾桶），严格满足 $\sum_j M_{ij} = 1.0$ 且 $|\sum_j w_j - 1.0| < 10^{-9}$。
- **Welford 单趟方差**：$\delta = x - \mu_{n-1}$，$\mu_n = \mu_{n-1} + \delta / n$，$M_{2,n} = M_{2,n-1} + \delta (x - \mu_n)$，$\sigma = \sqrt{\max(0, M_{2,n}/n) + \epsilon}$，避免大偏置抵消与零方差除零。
- **PSI 与 KS 漂移**：$PSI = \sum_b (p_{act,b} - p_{exp,b}) \ln(p_{act,b} / p_{exp,b})$，对空切片显式返回 `EMPTY_ACTUAL_SLICE` 而不除零。
- **OOD 置信门控**：使用冻结契约均值与方差计算对角马氏距离 $d = \sqrt{\frac{1}{K}\sum_k z_k^2}$ 与置信度 $c = \exp(-0.35 d^2) \cdot \text{coverage}$。
- **批不变性容限**：`batch=1` 与混合批输出向量及标量差异严格 `< 1e-6`。

## 3. 退化原因码表

| 原因码 | 触发场景 |
|---|---|
| `SCHEMA_WINDOW_OVERLAP` | 同范围两个未退役特征契约 UTC 生效区间交集非空 |
| `STALE_SCHEMA_CONFLICT` | 提交的 `expected_lock_version` 与 WAL 库内当前版本不匹配 |
| `OOD_TELEMETRY_REJECTED` | 工况传感器组合超出对角马氏距离阈值并触发区域兜底 |
| `EMPTY_ACTUAL_SLICE` | 漂移检测切片无有效样本，短路返回安全零值与状态码 |
| `FEATURE_DAG_CYCLE_DETECTED` | 特征处理阶段拓扑图存在有向环 |
| `OUT_OF_RANGE_*` / `MALFORMED_*` | 工况传感值超出物理量程或格式/单位非法 |
