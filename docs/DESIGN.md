# 系统设计文档 · 工程机械租赁推荐特征升版兼容与兜底（`leasing_rec_feats`）

## 1. 系统定位与架构概览

- 领域：AI/ML - 搜索与推荐
- 核心机制：对工地设备租赁实时工况特征流做物理单位规整与边界校验，依托 SQLite WAL + CAS 乐观锁推进机械特征契约版本，触发跨版本分箱分段线性质量桥接、配置摘要缓存失效重建及多层级区域机型先验兜底，通过 Welford 单趟方差、PSI/KS 漂移检测、OOD 置信度门控与因果 OOF 分割防穿越保护保证推荐特征帧在线一致性与血缘可回放。
- 使用者与场景：工程机械租赁推荐在线特征服务与特征工程值班工程师，在机械特征分箱升版或新区域新机型冷启工况异常时，输出跨版本对齐且带兜底原因码的推荐特征帧并落盘血缘。
- **业务对象与输出**：对象：工地设备租赁实时工况特征流与机械品类特征契约版本；结果：跨版本分箱对齐且带区域机型基线兜底的推荐特征帧
- **运行与存储基线**：零第三方运行时依赖；持久化采用本地 SQLite WAL 事务与原子 JSON 快照写入，支持只读目录挂载下自动回退临时运行目录。

## 2. 子系统职责与模块边界

各功能子系统采用物理子包隔离，仅通过公开契约（`contracts.py` / `service.py` / `__init__.py`）交互，模块依赖保持严格有向无环图（DAG）。

| 子系统 | 核心职责 | 调用入口 | 关键源码 | 对应测试 |
| --- | --- | --- | --- | --- |
| 工况报文解码 (`fleet_wire_decoder`) | 解析工地设备传感报文并归一物理单位 | `POST /api/decode` | `src/leasing_rec_feats/fleet_wire_decoder/wire_parser.py` `src/leasing_rec_feats/fleet_wire_decoder/contracts.py` `src/leasing_rec_feats/fleet_wire_decoder/service.py` | `tests/test_fleet_wire_decoder.py` |
| 特征契约注册 (`rig_schema_registry`) | 注册特征版本、检测 UTC 生效窗重叠并 CAS 升版 | `POST /api/schemas/promote` | `src/leasing_rec_feats/rig_schema_registry/schema_catalog.py` `src/leasing_rec_feats/rig_schema_registry/contracts.py` `src/leasing_rec_feats/rig_schema_registry/service.py` | `tests/test_rig_schema_registry.py` |
| 分箱兼容桥接 (`bucket_compat_shim`) | 执行跨版本分箱分段重叠映射与因果 OOF 拟合 | `POST /api/features/build` | `src/leasing_rec_feats/bucket_compat_shim/quantile_remapper.py` `src/leasing_rec_feats/bucket_compat_shim/contracts.py` `src/leasing_rec_feats/bucket_compat_shim/service.py` | `tests/test_bucket_compat_shim.py` |
| 工况漂移门控 (`telemetry_drift_gate`) | 计算 Welford 方差、PSI/KS 漂移与 OOD 拒识 | `POST /api/drift/check` | `src/leasing_rec_feats/telemetry_drift_gate/drift_monitor.py` `src/leasing_rec_feats/telemetry_drift_gate/contracts.py` `src/leasing_rec_feats/telemetry_drift_gate/service.py` | `tests/test_telemetry_drift_gate.py` |
| 区域先验兜底 (`region_prior_bank`) | 拟合因果 OOF 区域机型先验并按层级冷启回填 | `POST /api/features/build` | `src/leasing_rec_feats/region_prior_bank/prior_backfill.py` `src/leasing_rec_feats/region_prior_bank/contracts.py` `src/leasing_rec_feats/region_prior_bank/service.py` | `tests/test_region_prior_bank.py` |
| 摘要失效缓存 (`digest_feat_cache`) | 校验阶段 DAG 无环并按配置摘要缓存/失效 | `POST /api/schemas/promote` | `src/leasing_rec_feats/digest_feat_cache/digest_cache.py` `src/leasing_rec_feats/digest_feat_cache/contracts.py` `src/leasing_rec_feats/digest_feat_cache/service.py` | `tests/test_digest_feat_cache.py` |
| 特征血缘台账 (`lease_lineage_store`) | 编排特征构建、落盘 WAL 血缘并审计批不变性 | `GET /api/lineage` | `src/leasing_rec_feats/lease_lineage_store/lineage_ledger.py` `src/leasing_rec_feats/lease_lineage_store/contracts.py` `src/leasing_rec_feats/lease_lineage_store/service.py` | `tests/test_lease_lineage_store.py` |

## 3. 边界条件与可靠性设计

下表汇总系统在数值计算、时间窗口、并发版本、数据隔离及状态同步等关键边界上的工程保护策略：

| 边界场景 | 异常风险与背景 | 工程实现方案 | 代码位置 | 验证测试 |
| --- | --- | --- | --- | --- |
| 版本生效时间窗重叠控制 | 同品类范围两版契约 UTC 生效窗交叉；直觉处理易导致：随查询排序随机命中某一版本 | 半开区间 `[effective_from, effective_to)` 交集检出 `SCHEMA_WINDOW_OVERLAP` | `src/leasing_rec_feats/rig_schema_registry/schema_catalog.py:62` | `tests/test_rig_schema_registry.py::TestRigSchemaRegistry::test_overlapping_utc_windows_rejected` |
| 并发更新乐观锁冲突拦截 (并发升版或陈旧 `lock_version` 覆盖新契约) | 后写无条件覆写导致版本回退 | SQLite WAL `BEGIN IMMEDIATE` 内校验 CAS `lock_version`，冲突返回 409 | `src/leasing_rec_feats/core/lease_wal.py:223` | `tests/test_rig_schema_registry.py::TestRigSchemaRegistry::test_stale_lock_version_rejected_on_promote` |
| 单趟方差归约与零方差保护 | 发动机小时数 `1e5+delta` 偏移或常数值方差计算；直觉处理易导致：`E[x^2]-E[x]^2` 负值开方或零方差除零 | Welford 单趟在线归约并将 `eps` 置于 `sqrt(var + eps)` 内 | `src/leasing_rec_feats/telemetry_drift_gate/drift_monitor.py:15` | `tests/test_telemetry_drift_gate.py::TestTelemetryDriftGate::test_welford_large_offset_avoids_catastrophic_cancellation` |
| 时序防穿越与折外隔离 | 分位数边界或区域目标先验在全量数据拟合；直觉处理易导致：评估集或未来时刻工况泄漏进训练集 | 严格限定 `split_tag=="train"` 且 `event_ts_utc < cutoff_ts`，并按 OOF 折拟合 | `src/leasing_rec_feats/bucket_compat_shim/quantile_remapper.py:135` | `tests/test_bucket_compat_shim.py::TestBucketCompatShim::test_causal_oof_quantile_fit_ignores_future_and_eval_leakage` |
| 空集与零正样本安全评测 | 空切片或零计数分箱导致 PSI/KS 除零崩溃；直觉处理易导致：直接 `p_act/p_exp` 或除以 0 抛 `ZeroDivisionError` | 显式短路空切片返回 `EMPTY_ACTUAL_SLICE`，对零计数箱加平滑地板 | `src/leasing_rec_feats/telemetry_drift_gate/drift_monitor.py:64` | `tests/test_telemetry_drift_gate.py::TestTelemetryDriftGate::test_empty_slice_drift_check_returns_safe_status` |
| 置信度校准与分布外拒识 | 异常超压或未知设备工况直接进入推荐特征；直觉处理易导致：未校准噪声以高置信度放行污染排序 | 基于冻结基线的对角马氏距离与置信度门限拦截 `OOD_TELEMETRY_REJECTED` 并兜底 | `src/leasing_rec_feats/telemetry_drift_gate/drift_monitor.py:109` | `tests/test_telemetry_drift_gate.py::TestTelemetryDriftGate::test_ood_telemetry_rejected_by_confidence_gate` |
| 单条与拼批推理结果一致性 | 混长短/混异常批与单条推理输出不一致；直觉处理易导致：跨样本统计耦合导致同台设备在拼批时分箱漂移 | 在线构帧只读冻结先验快照（请求内禁止重拟合），逐帧独立对齐与门控；按 frame_id 顺序无关严格对账 + 随机重排/拆批 fuzz，差值 `<1e-6` | `src/leasing_rec_feats/lease_lineage_store/service.py` | `tests/test_batch_invariance_hardened.py` |
| 高峰出批尾延迟与连接风暴 | 每帧新建 SQLite 连接并多次独立提交，fsync 随帧数线性放大；直觉处理易导致：高峰期单帧均摊延迟飙升 | 线程局部持久连接池 + 进程级写锁，缓存/血缘按子批批量事务一次提交 | `src/leasing_rec_feats/core/lease_wal.py` | `tests/test_vault_concurrency.py` |
| 峰值内存随批长线性增长 | 全量解码/对齐/组装列表与漂移统计常驻；直觉处理易导致：大批 OOM | 子批流式处理只保留当前子批，定长漂移直方图，内存 LRU 限到构帧窗口，峰值由子批大小决定 | `src/leasing_rec_feats/lease_lineage_store/framing_planner.py` | `tests/test_streaming_memory.py` |
| 合批导致先到设备等待过久 | 无系统级拆批，调用方自行决定批大小；直觉处理易导致：队头设备尾延迟不可控 | 纯函数构帧规划按帧计数/字节/队头等待预算拆批，与特征内容解耦，不影响逐帧结果 | `src/leasing_rec_feats/lease_lineage_store/framing_planner.py` | `tests/test_framing_planner.py` |
| 切契/回滚时线上误用版本 | 仅取当前 ACTIVE 而不看事件时刻；直觉处理易导致：历史帧被新版契约重算 | 半开 UTC 窗口 `get_effective_schema` 解析唯一生效契约（DRAFT/STAGED 不生效），血缘落盘实际锁版本与生效窗 | `src/leasing_rec_feats/rig_schema_registry/schema_catalog.py` | `tests/test_effective_window.py` |
| 版本与参数变更缓存自动失效 | 契约升版或策略超参变更后命中陈旧缓存，或阶段图成环；直觉处理易导致：继续复用旧版分箱向量导致线上线下错位 | Kahn DAG 检环 + `SHA-256` 配置摘要键并在升版 WAL 事务内原子失效重建 | `src/leasing_rec_feats/digest_feat_cache/digest_cache.py:13` | `tests/test_digest_feat_cache.py::TestDigestFeatCache::test_schema_or_policy_change_invalidates_stale_cache` |

## 4. 核心不变式与一致性约束

- 分箱质量守恒不变量：跨版本重叠映射矩阵每行及任意输入直方图投影后权重和严格为 `1.0`（误差 `< 1e-9`）。
- 批不变性不变量：`batch=1` 逐帧推理与混合批（含正常、OOD 与缺失传感帧）推理在分箱权重、最终利用率、兜底层级和原因码上完全一致（误差 `< 1e-6`），且对任意重排与任意拆批保持不变（按 frame_id 顺序无关对账）。
- 在线只读先验不变量：在线构帧不拟合、不写先验库；先验仅由升版/管理路径刷新，同一帧的输出不随同批其他帧变化。
- 版本单活与失效不变量：同品类范围任意时刻至多一个 `ACTIVE` 契约，升版后旧 `config_digest` 缓存立即可见失效。
- 生效版本可回放不变量：开启 `effective_at_ts` 后每帧按事件时刻的半开 UTC 窗口解析唯一生效契约，血缘记录实际 `schema_lock_version` 与生效窗，切契/回滚后历史帧仍可按原版本回放。
- 有界内存不变量：流式构帧峰值内存由子批大小（帧计数/字节/等待预算）决定，不随总流长度线性增长。

## 5. 运行边界与非目标范围

- 当前区域先验内置华东、西南、华北、华南四区基线，新拓展海外工程区域的初始均值需通过策略配置文件补充。
