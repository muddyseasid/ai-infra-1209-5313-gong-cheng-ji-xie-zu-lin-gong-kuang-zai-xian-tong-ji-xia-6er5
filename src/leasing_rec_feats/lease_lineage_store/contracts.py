"""Data contracts for feature lineage persistence, replay reconciliation, and invariance checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LineageAuditEntry:
    """Persisted lineage audit entry linking a recommended feature frame to its WAL sequence."""

    lineage_id: str
    batch_id: str
    frame_id: str
    schema_id: str
    config_digest: str
    fallback_used: bool
    reason_codes: tuple[str, ...]
    wal_seq: int
    vector: dict[str, Any]
    schema_lock_version: int = 1
    effective_from: str = ""
    effective_to: str = ""


@dataclass(frozen=True)
class FeatureBatchResponse:
    """Complete output of building recommendation feature frames for a telemetry batch."""

    batch_id: str
    active_schema_id: str
    config_digest: str
    frames: tuple[dict[str, Any], ...]
    drift_summary: dict[str, dict[str, Any]]
    cache_hits: int
    cache_misses: int
    fallback_count: int
    wal_sequences: tuple[int, ...]
    sub_batch_count: int = 1
    sub_batch_plan: tuple[dict[str, Any], ...] = ()
    resolved_versions: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class BatchInvarianceReport:
    """Reconciliation report comparing batch=1 single-frame output vs mixed-batch output."""

    batch_id: str
    frame_count: int
    max_bucket_weight_diff: float
    max_scalar_diff: float
    reason_mismatch_count: int
    invariant_passed: bool
