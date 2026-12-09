"""Command-line interface for leasing recommendation feature compatibility and fallback."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from leasing_rec_feats.core import OptimisticConflictError
from leasing_rec_feats.lease_lineage_store import LeaseLineageStoreService


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_policy(policy_path: str | Path | None = None) -> dict[str, Any]:
    """Load leasing policy JSON from explicit path, env var, or default project config."""
    target = Path(policy_path) if policy_path else Path(
        os.environ.get("LEASING_POLICY_PATH", _project_root() / "configs" / "leasing_policy.json")
    )
    if not target.is_absolute():
        target = _project_root() / target
    return json.loads(target.read_text(encoding="utf-8"))


def load_sample_json(filename: str) -> dict[str, Any]:
    """Load a bundled sample dataset JSON file."""
    path = _project_root() / "sample_data" / filename
    return json.loads(path.read_text(encoding="utf-8"))


def build_engine(db_path: str | None = None, policy_path: str | None = None) -> LeaseLineageStoreService:
    """Instantiate LeaseLineageStoreService and seed sample schemas if empty."""
    resolved_db = db_path or os.environ.get("LEASING_DB_PATH")
    if not resolved_db:
        resolved_db = str(Path(tempfile.gettempdir()) / "leasing_rec_feats_cli.db")
    engine = LeaseLineageStoreService(resolved_db, load_policy(policy_path))
    rollout = load_sample_json("schema_rollout.json")
    engine.bootstrap_schemas(rollout["schemas"])
    return engine


def run_demo(engine: LeaseLineageStoreService) -> dict[str, Any]:
    """Execute standard telemetry stream processing and schema v2 promotion propagation."""
    stream = load_sample_json("telemetry_stream.json")
    v1_out = engine.build_feature_frames(
        batch_id=stream["batch_id"] + "-v1",
        raw_frames=stream["frames"],
        cutoff_ts_utc=stream["cutoff_ts"],
    )
    v2 = engine.schemas.get_schema("rig-feat-v2")
    upgrade_info = None
    if v2 and v2.status != "ACTIVE":
        upgrade_info = engine.upgrade_schema_and_propagate(
            schema_id="rig-feat-v2",
            expected_lock_version=v2.lock_version,
            cutoff_ts_utc=stream["cutoff_ts"],
            training_payloads=stream["frames"],
        )
    v2_out = engine.build_feature_frames(
        batch_id=stream["batch_id"] + "-v2",
        raw_frames=stream["frames"],
        cutoff_ts_utc=stream["cutoff_ts"],
        source_schema_id="rig-feat-v1",
    )
    return {
        "mode": "demo",
        "v1_batch": {
            "active_schema_id": v1_out.active_schema_id,
            "config_digest": v1_out.config_digest,
            "frame_count": len(v1_out.frames),
            "fallback_count": v1_out.fallback_count,
        },
        "upgrade_propagation": upgrade_info,
        "v2_batch": {
            "active_schema_id": v2_out.active_schema_id,
            "config_digest": v2_out.config_digest,
            "frame_count": len(v2_out.frames),
            "cache_hits": v2_out.cache_hits,
            "cache_misses": v2_out.cache_misses,
            "fallback_count": v2_out.fallback_count,
            "drift_summary": v2_out.drift_summary,
            "frames": list(v2_out.frames),
        },
    }


def run_degraded(engine: LeaseLineageStoreService) -> dict[str, Any]:
    """Execute degraded telemetry scenarios including OOD, null sentinels, overlap, and stale lock."""
    degraded = load_sample_json("degraded_telemetry.json")
    batch_out = engine.build_feature_frames(
        batch_id=degraded["batch_id"],
        raw_frames=degraded["frames"],
        cutoff_ts_utc=degraded["cutoff_ts"],
    )

    overlap_error = ""
    try:
        v1 = engine.schemas.get_schema("rig-feat-v1")
        assert v1 is not None
        engine.schemas.register_schema(
            schema_id="rig-feat-overlap-probe",
            category_scope="all_machinery",
            version_num=99,
            status="STAGED",
            effective_from="2026-12-05T12:00:00Z",
            effective_to="2026-12-10T00:00:00Z",
            bins={k: list(v) for k, v in v1.bins.items()},
            baseline_stats=v1.baseline_stats,
        )
    except ValueError as exc:
        overlap_error = str(exc)

    stale_error = ""
    try:
        engine.schemas.promote_schema("rig-feat-v2", expected_lock_version=999)
    except OptimisticConflictError as exc:
        stale_error = str(exc)

    welford_const = engine.drift_gate.compute_online_stats([100420.0, 100420.0, 100420.0])
    return {
        "mode": "degraded",
        "batch_id": batch_out.batch_id,
        "fallback_count": batch_out.fallback_count,
        "frames": list(batch_out.frames),
        "overlap_rejection": overlap_error,
        "stale_lock_rejection": stale_error,
        "constant_feature_welford": {
            "mean": welford_const.mean,
            "variance": welford_const.variance,
            "std": welford_const.std,
            "is_constant": welford_const.is_constant,
        },
    }


def run_promote(engine: LeaseLineageStoreService, schema_id: str, expected_lock: int) -> dict[str, Any]:
    """Promote a schema version and invalidate stale digest caches."""
    stream = load_sample_json("telemetry_stream.json")
    return engine.upgrade_schema_and_propagate(
        schema_id=schema_id,
        expected_lock_version=expected_lock,
        cutoff_ts_utc=stream["cutoff_ts"],
        training_payloads=stream["frames"],
    )


def run_audit(engine: LeaseLineageStoreService) -> dict[str, Any]:
    """Run batch=1 vs mixed-batch invariance and return recent WAL lineage."""
    stream = load_sample_json("telemetry_stream.json")
    inv = engine.verify_batch_invariance(
        batch_id=stream["batch_id"],
        raw_frames=stream["frames"],
        cutoff_ts_utc=stream["cutoff_ts"],
    )
    lineage = engine.list_lineage(limit=10)
    return {
        "mode": "audit",
        "invariance": {
            "batch_id": inv.batch_id,
            "frame_count": inv.frame_count,
            "max_bucket_weight_diff": inv.max_bucket_weight_diff,
            "max_scalar_diff": inv.max_scalar_diff,
            "reason_mismatch_count": inv.reason_mismatch_count,
            "invariant_passed": inv.invariant_passed,
        },
        "recent_lineage_count": len(lineage),
    }


def run_fuzz(engine: LeaseLineageStoreService, trials: int, stream_size: int) -> dict[str, Any]:
    """Run property-style fuzz trials proving reorder/split invariance on randomized streams."""
    from leasing_rec_feats.lease_lineage_store.fuzzing import run_fuzz_trials

    return run_fuzz_trials(
        engine,
        trials=trials,
        stream_size=stream_size,
        cutoff_ts_utc="2026-12-05T08:00:00Z",
    )


def run_fault_replay(engine: LeaseLineageStoreService) -> dict[str, Any]:
    """Replay the degraded telemetry capture and verify deterministic fallback and lineage."""
    from leasing_rec_feats.lease_lineage_store.fault_replay import replay_fault_capture

    degraded = load_sample_json("degraded_telemetry.json")
    return replay_fault_capture(
        engine,
        batch_id=degraded["batch_id"],
        frames=degraded["frames"],
        cutoff_ts_utc=degraded["cutoff_ts"],
    )


def run_bench(engine: LeaseLineageStoreService, sizes: list[int]) -> dict[str, Any]:
    """Measure streaming throughput, tail latency, and bounded peak memory."""
    from leasing_rec_feats.lease_lineage_store.benchmarking import run_benchmark

    stream = load_sample_json("telemetry_stream.json")
    return run_benchmark(
        engine,
        template_frames=stream["frames"],
        sizes=sizes,
        cutoff_ts_utc=stream["cutoff_ts"],
    )


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser with demo, degraded, promote, and audit subcommands."""
    parser = argparse.ArgumentParser(prog="leasing-rec-feats")
    parser.add_argument("--db-path", default=None, help="SQLite WAL database path")
    parser.add_argument("--policy-path", default=None, help="Policy JSON path")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run standard telemetry stream and schema rollout")
    sub.add_parser("degraded", help="Run degraded telemetry, overlap, and stale-lock scenarios")
    promote_cmd = sub.add_parser("promote", help="Promote a schema version atomically via CAS")
    promote_cmd.add_argument("--schema-id", required=True)
    promote_cmd.add_argument("--expected-lock", type=int, required=True)
    sub.add_parser("audit", help="Verify batch=1 invariance and inspect lineage ledger")
    fuzz_cmd = sub.add_parser("fuzz", help="Property fuzz for reorder/split batch invariance")
    fuzz_cmd.add_argument("--trials", type=int, default=20)
    fuzz_cmd.add_argument("--stream-size", type=int, default=48)
    sub.add_parser("fault-replay", help="Replay degraded capture and verify deterministic recovery")
    bench_cmd = sub.add_parser("bench", help="Benchmark throughput, tail latency, and peak memory")
    bench_cmd.add_argument("--sizes", type=int, nargs="+", default=[256, 1000, 2000, 4000])
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint printing structured JSON to stdout."""
    parser = build_parser()
    args = parser.parse_args(argv)
    engine = build_engine(db_path=args.db_path, policy_path=args.policy_path)
    if args.command == "demo":
        result = run_demo(engine)
    elif args.command == "degraded":
        result = run_degraded(engine)
    elif args.command == "promote":
        result = run_promote(engine, args.schema_id, args.expected_lock)
    elif args.command == "fuzz":
        result = run_fuzz(engine, args.trials, args.stream_size)
    elif args.command == "fault-replay":
        result = run_fault_replay(engine)
    elif args.command == "bench":
        result = run_bench(engine, args.sizes)
    else:
        result = run_audit(engine)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
