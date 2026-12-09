# 架构与核心设计 · leasing_rec_feats — 工程机械租赁推荐线上特征升版兼容与冷启兜底引擎

- **运行栈**：Python 3.11 标准库（CLI + HTTP JSON API + SQLite WAL）
- **核心机制**：对工地设备租赁实时工况特征流做物理单位规整与边界校验，依托 SQLite WAL + CAS 乐观锁推进机械特征契约版本，触发跨版本分箱分段线性质量桥接、配置摘要缓存失效重建及多层级区域机型先验兜底，通过 Welford 单趟方差、PSI/KS 漂移检测、OOD 置信度门控与因果 OOF 分割防穿越保护保证推荐特征帧在线一致性与血缘可回放。
- **业务场景**：工程机械租赁推荐在线特征服务与特征工程值班工程师，在机械特征分箱升版或新区域新机型冷启工况异常时，输出跨版本对齐且带兜底原因码的推荐特征帧并落盘血缘。

## 子系统与模块边界

| 子系统 | 核心职责 | 核心源码 | 单元测试 |
| --- | --- | --- | --- |
| 工况报文解码 (`fleet_wire_decoder`) | 解析工地设备传感报文并归一物理单位 | `src/leasing_rec_feats/fleet_wire_decoder/wire_parser.py` `src/leasing_rec_feats/fleet_wire_decoder/contracts.py` `src/leasing_rec_feats/fleet_wire_decoder/service.py` | `tests/test_fleet_wire_decoder.py` |
| 特征契约注册 (`rig_schema_registry`) | 注册特征版本、检测 UTC 生效窗重叠并 CAS 升版 | `src/leasing_rec_feats/rig_schema_registry/schema_catalog.py` `src/leasing_rec_feats/rig_schema_registry/contracts.py` `src/leasing_rec_feats/rig_schema_registry/service.py` | `tests/test_rig_schema_registry.py` |
| 分箱兼容桥接 (`bucket_compat_shim`) | 执行跨版本分箱分段重叠映射与因果 OOF 拟合 | `src/leasing_rec_feats/bucket_compat_shim/quantile_remapper.py` `src/leasing_rec_feats/bucket_compat_shim/contracts.py` `src/leasing_rec_feats/bucket_compat_shim/service.py` | `tests/test_bucket_compat_shim.py` |
| 工况漂移门控 (`telemetry_drift_gate`) | 计算 Welford 方差、PSI/KS 漂移与 OOD 拒识 | `src/leasing_rec_feats/telemetry_drift_gate/drift_monitor.py` `src/leasing_rec_feats/telemetry_drift_gate/contracts.py` `src/leasing_rec_feats/telemetry_drift_gate/service.py` | `tests/test_telemetry_drift_gate.py` |
| 区域先验兜底 (`region_prior_bank`) | 拟合因果 OOF 区域机型先验并按层级冷启回填 | `src/leasing_rec_feats/region_prior_bank/prior_backfill.py` `src/leasing_rec_feats/region_prior_bank/contracts.py` `src/leasing_rec_feats/region_prior_bank/service.py` | `tests/test_region_prior_bank.py` |
| 摘要失效缓存 (`digest_feat_cache`) | 校验阶段 DAG 无环并按配置摘要缓存/失效 | `src/leasing_rec_feats/digest_feat_cache/digest_cache.py` `src/leasing_rec_feats/digest_feat_cache/contracts.py` `src/leasing_rec_feats/digest_feat_cache/service.py` | `tests/test_digest_feat_cache.py` |
| 特征血缘台账 (`lease_lineage_store`) | 编排特征构建、落盘 WAL 血缘并审计批不变性 | `src/leasing_rec_feats/lease_lineage_store/lineage_ledger.py` `src/leasing_rec_feats/lease_lineage_store/contracts.py` `src/leasing_rec_feats/lease_lineage_store/service.py` | `tests/test_lease_lineage_store.py` |

## 关键工程约束与不变量

| 约束编号 | 边界场景与工程实现 | 实现位置 | 回归测试 |
| --- | --- | --- | --- |
| INV-01 | 同品类范围两版契约 UTC 生效窗交叉：半开区间 `[effective_from, effective_to)` 交集检出 `SCHEMA_WINDOW_OVERLAP` | `src/leasing_rec_feats/rig_schema_registry/schema_catalog.py:62` | `tests/test_rig_schema_registry.py::TestRigSchemaRegistry::test_overlapping_utc_windows_rejected` |
| INV-02 | 并发升版或陈旧 `lock_version` 覆盖新契约：SQLite WAL `BEGIN IMMEDIATE` 内校验 CAS `lock_version`，冲突返回 409 | `src/leasing_rec_feats/core/lease_wal.py:223` | `tests/test_rig_schema_registry.py::TestRigSchemaRegistry::test_stale_lock_version_rejected_on_promote` |
| INV-03 | 发动机小时数 `1e5+delta` 偏移或常数值方差计算：Welford 单趟在线归约并将 `eps` 置于 `sqrt(var + eps)` 内 | `src/leasing_rec_feats/telemetry_drift_gate/drift_monitor.py:15` | `tests/test_telemetry_drift_gate.py::TestTelemetryDriftGate::test_welford_large_offset_avoids_catastrophic_cancellation` |
| INV-04 | 分位数边界或区域目标先验在全量数据拟合：严格限定 `split_tag=="train"` 且 `event_ts_utc < cutoff_ts`，并按 OOF 折拟合 | `src/leasing_rec_feats/bucket_compat_shim/quantile_remapper.py:135` | `tests/test_bucket_compat_shim.py::TestBucketCompatShim::test_causal_oof_quantile_fit_ignores_future_and_eval_leakage` |
| INV-05 | 空切片或零计数分箱导致 PSI/KS 除零崩溃：显式短路空切片返回 `EMPTY_ACTUAL_SLICE`，对零计数箱加平滑地板 | `src/leasing_rec_feats/telemetry_drift_gate/drift_monitor.py:64` | `tests/test_telemetry_drift_gate.py::TestTelemetryDriftGate::test_empty_slice_drift_check_returns_safe_status` |
| INV-06 | 异常超压或未知设备工况直接进入推荐特征：基于冻结基线的对角马氏距离与置信度门限拦截 `OOD_TELEMETRY_REJECTED` 并兜底 | `src/leasing_rec_feats/telemetry_drift_gate/drift_monitor.py:109` | `tests/test_telemetry_drift_gate.py::TestTelemetryDriftGate::test_ood_telemetry_rejected_by_confidence_gate` |
| INV-07 | 混长短/混异常批与单条推理输出不一致：推理态严格锁定冻结契约基线，逐帧独立对齐与门控，差值 `<1e-6` | `src/leasing_rec_feats/bucket_compat_shim/service.py:58` | `tests/test_lease_lineage_store.py::TestLeaseLineageStore::test_batch_one_vs_mixed_batch_invariance_on_clean_and_degraded` |
| INV-08 | 契约升版或策略超参变更后命中陈旧缓存，或阶段图成环：Kahn DAG 检环 + `SHA-256` 配置摘要键并在升版 WAL 事务内原子失效重建 | `src/leasing_rec_feats/digest_feat_cache/digest_cache.py:13` | `tests/test_digest_feat_cache.py::TestDigestFeatCache::test_schema_or_policy_change_invalidates_stale_cache` |
