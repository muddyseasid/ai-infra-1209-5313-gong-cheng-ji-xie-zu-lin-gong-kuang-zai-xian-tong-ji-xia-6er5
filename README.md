> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# leasing_rec_feats — 工程机械租赁推荐线上特征升版兼容与冷启兜底引擎

面向工程机械租赁推荐系统的纯 Python 3.11 标准库后端服务：将工地设备实时工况特征流解码并规整物理单位，基于 SQLite WAL 与乐观锁推进机械品类特征契约版本，自动执行跨版本分箱分段线性质量桥接、Welford 在线方差与 PSI/KS 漂移检测、OOD 置信度门控与区域机型基线兜底，并持久化特征摘要缓存失效与血缘审计账本。

## 在线构帧核心保证

- **批不变性**：在线构帧只读冻结先验快照（请求内不重拟合、不写先验库），逐帧独立对齐/门控/兜底；任意重排或系统拆批后，逐条特征与单算（batch=1）严格对齐（容差 `<1e-6`），由 `fuzz` 与按 frame_id 的顺序无关对账守护。
- **系统级拆批**：`framing_planner` 仅依据帧计数、估算字节与队头等待预算决定何时拆批，与特征内容解耦；合批多处理设备但不让先到设备无限等待。
- **生效版本唯一**：开启 `effective_at_ts` 后按事件时刻的半开 UTC 窗口解析唯一生效契约（DRAFT/STAGED 永不生效），切契/回滚只认生效版；血缘落盘实际 `schema_lock_version` 与生效窗。
- **有界内存与低尾延迟**：子批流式处理 + 定长漂移直方图 + 窗口化内存 LRU + 持久连接池/批量事务，峰值内存由子批大小决定而非总流长度（实测与新旧对比见 `bench/REPORT.md`）。

## 目录结构

- `src/leasing_rec_feats/core/lease_wal.py`：SQLite WAL 事务存储、乐观锁 CAS 控制与缓存/血缘事件表
- `src/leasing_rec_feats/fleet_wire_decoder/`：工地工况报文解码、全角/单位归一与物理量程核验
- `src/leasing_rec_feats/rig_schema_registry/`：机械特征契约注册、半开 UTC 生效窗重叠检测与 CAS 升版
- `src/leasing_rec_feats/bucket_compat_shim/`：跨版本分箱分段重叠质量映射与因果 OOF 分位数拟合
- `src/leasing_rec_feats/telemetry_drift_gate/`：Welford 单趟方差、PSI/KS 漂移监控与 OOD 置信度门控
- `src/leasing_rec_feats/region_prior_bank/`：多层级区域机型冷启先验库与 OOF 贝叶斯平滑兜底
- `src/leasing_rec_feats/digest_feat_cache/`：特征计算图 DAG 检环与配置摘要失效缓存（线程安全 LRU + WAL 批量读写）
- `src/leasing_rec_feats/lease_lineage_store/`：系统级拆批构帧规划、流式特征帧编排、生效版本血缘落盘与 `batch=1`/重排/拆批批不变性对账
- `src/leasing_rec_feats/cli.py`：`demo`、`degraded`、`promote`、`audit`、`fuzz`、`fault-replay`、`bench` 命令行子命令
- `src/leasing_rec_feats/server.py`：`ThreadingHTTPServer` JSON API 服务（默认端口 `18413`）

## 快速运行

```bash
# 运行全部单元测试（Python 3.11 纯标准库）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行标准演示与退化场景 CLI
PYTHONPATH=src python3 -m leasing_rec_feats.cli demo
PYTHONPATH=src python3 -m leasing_rec_feats.cli degraded
PYTHONPATH=src python3 -m leasing_rec_feats.cli audit

# 在线构帧可靠性验证：重排/拆批 fuzz、退化故障重放、性能与峰值内存基准
PYTHONPATH=src python3 -m leasing_rec_feats.cli fuzz --trials 40 --stream-size 64
PYTHONPATH=src python3 -m leasing_rec_feats.cli fault-replay
PYTHONPATH=src python3 -m leasing_rec_feats.cli bench --sizes 256 1000 2000 4000

# 启动 HTTP 服务
PYTHONPATH=src python3 -m leasing_rec_feats.server --host 127.0.0.1 --port 18413
```
