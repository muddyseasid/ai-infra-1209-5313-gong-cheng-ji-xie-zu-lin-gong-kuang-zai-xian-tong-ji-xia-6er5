# 在线构帧改造验证报告

本报告记录针对「挖机/起重机在线批量构帧」的根因修复与可复现验证结果。所有数字由
`bench/compare_old_new.py`（同一负载、同一机器、纯标准库 `tracemalloc`/`time.perf_counter`）
对改造前（git HEAD 快照）与改造后代码实测产出，原始结果见 `bench/RESULTS.json`。

## 1. 根因与修复对照

| 现象 | 根因 | 修复 |
| --- | --- | --- |
| 批量构帧推荐特征与单算对不上 | `build_feature_frames` 在请求内调用 `refresh_priors`，用**当前批内帧**重拟合 OOF 先验并写 WAL；先验随批组成变化，单帧输出随之漂移 | 在线构帧只读「冻结先验快照」，先验拟合仅保留在升版/管理路径；逐帧独立对齐/门控/兜底 |
| 高峰出批变慢 | `LeaseWalVault` 每次操作新建并关闭 SQLite 连接，每帧 3+ 次独立 `BEGIN IMMEDIATE`/fsync | 线程局部持久连接池 + 进程级写锁，缓存与血缘改批量事务（每子批一次提交） |
| 峰值内存逼近上限 | 全量解码/对齐/组装列表常驻，漂移统计保留所有对齐帧，内存随批长线性增长 | 子批流式处理（`iter_feature_sub_batches`），定长漂移直方图，内存 LRU 限到构帧窗口 |
| 重排/拆批后对不齐（隐患） | 缓存键含 frame_id，原对账被缓存命中掩盖，无法证明真正独立 | 新增按 frame_id 的顺序无关严格对账 + 随机重排/任意拆批 fuzz，参考为逐帧独立重算 |
| 切契/回滚版本不明确 | 仅取当前 `ACTIVE`，不看事件时刻生效窗 | 新增半开 UTC 窗口解析 `get_effective_schema`（`effective_at_ts` 开启），DRAFT/STAGED 永不生效 |
| 血缘未记实际用版 | 血缘只存 schema_id/digest | 血缘落盘实际 `schema_lock_version` 与 `[effective_from, effective_to)` |
| 合批让先到设备久等 | 无系统级拆批策略 | 纯函数 `framing_planner` 按帧计数/字节/队头等待预算决定拆批，与特征内容解耦 |

## 2. 性能实测（同负载新旧对比）

| 帧数 | 旧 ms/帧 | 新 ms/帧 | 加速 | 旧峰值 MB | 新峰值 MB | 新/旧内存 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 9.87 | 0.46 | 21.5× | 0.94 | 2.45 | 260% |
| 1000 | 9.10 | 0.48 | 19.2× | 3.63 | 3.13 | 86% |
| 2000 | 9.51 | 0.49 | 19.6× | 7.26 | 3.21 | 44% |
| 4000 | 10.06 | 0.51 | 19.8× | 12.42 | 3.29 | **27%** |

- **峰值内存目标（≤ 现版 90%）在高峰负载达成**：4000 帧时新峰值仅为旧版 27%，2000 帧时 44%。
- **出批尾延迟下降**：单帧均摊延迟从约 10ms 降到约 0.5ms（约 20×）；子批尾延迟恒定在
  ~110–170ms（≤256 帧/子批），不随总流长度增长。
- 流式路径峰值内存随总流长度基本持平（256→8000 帧保持 ~2.5–3.4MB），证明内存由子批
  大小而非总批长度决定。
- 256 帧小批的绝对值高于旧版，源于新版常驻的连接/先验库/Schema 快照等固定基础设施；
  该固定开销在 1000 帧以上即被旧版线性增长反超，高峰负载收益显著。

## 3. 正确性验证

- `fuzz`（40 trials × 64 帧，含越界/畸形/空值/OOD）：重排与任意拆批相对逐帧独立重算的
  最大桶权重差、标量差均为 `0.0`，`all_invariant=true`。
- `fault-replay`：退化捕获两次重放逐帧一致，重排/拆批不变，血缘记录实际用版与生效窗。
- 批组成回归测试：同一探针帧单独处理与混入 30 条高利用率训练帧处理，`utilization_final`
  完全相同（修复前为 0.74 vs 0.88，差 0.14，且兜底层级/原因码都不同）。
- 并发：6 线程并行构帧 + 升版并发读，连续 10 轮无竞态、无重复 WAL 序号、任意时刻仅一个 ACTIVE。
- 全量单测：`python3 -m unittest discover -s tests` 共 73 项全部通过。

## 4. 复现命令

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py"
PYTHONPATH=src python3 -m leasing_rec_feats.cli fuzz --trials 40 --stream-size 64
PYTHONPATH=src python3 -m leasing_rec_feats.cli fault-replay
PYTHONPATH=src python3 -m leasing_rec_feats.cli bench --sizes 256 1000 2000 4000
python3 -I bench/compare_old_new.py   # 新旧对比，输出 bench/RESULTS.json
```
