"""Contracts for machinery feature contract versions and rollout state transitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


VALID_SCHEMA_STATUSES = frozenset({"DRAFT", "STAGED", "ACTIVE", "RETIRED"})


@dataclass(frozen=True)
class RigFeatureSchema:
    """Versioned machinery feature contract with quantile bin edges and baseline stats."""

    schema_id: str
    category_scope: str
    version_num: int
    status: str
    effective_from: str
    effective_to: str
    bins: dict[str, tuple[float, ...]]
    baseline_stats: dict[str, dict[str, Any]]
    schema_digest: str
    lock_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        """Serialize schema contract to JSON-friendly dictionary."""
        return {
            "schema_id": self.schema_id,
            "category_scope": self.category_scope,
            "version_num": self.version_num,
            "status": self.status,
            "effective_from": self.effective_from,
            "effective_to": self.effective_to,
            "bins": {k: list(v) for k, v in self.bins.items()},
            "baseline_stats": self.baseline_stats,
            "schema_digest": self.schema_digest,
            "lock_version": self.lock_version,
        }


@dataclass(frozen=True)
class SchemaOverlapDiagnostic:
    """Diagnostic record emitted when two schemas in the same scope share UTC windows."""

    category_scope: str
    left_schema_id: str
    right_schema_id: str
    overlap_start: str
    overlap_end: str
    reason_code: str = "SCHEMA_WINDOW_OVERLAP"


@dataclass(frozen=True)
class SchemaPromotionReceipt:
    """Receipt returned when a schema version advances atomically via WAL CAS."""

    schema_id: str
    previous_active_id: str | None
    new_status: str
    lock_version: int
    wal_seq: int
    schema_digest: str
    invalidated_cache_rows: int = 0
