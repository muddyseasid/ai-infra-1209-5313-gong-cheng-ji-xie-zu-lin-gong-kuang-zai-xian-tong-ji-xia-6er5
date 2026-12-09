"""Service facade for machinery feature schema registration, overlap arbitration, and CAS promotion."""

from __future__ import annotations

import json
from typing import Any

from leasing_rec_feats.core import LeaseWalVault

from .contracts import VALID_SCHEMA_STATUSES, RigFeatureSchema, SchemaOverlapDiagnostic, SchemaPromotionReceipt
from .schema_catalog import (
    compute_schema_digest,
    detect_window_overlaps,
    parse_utc_instant,
    row_to_schema,
    select_effective_schema,
    validate_bin_edges,
)


class RigSchemaRegistryService:
    """Manages machinery feature schema lifecycle backed by LeaseWalVault."""

    def __init__(self, vault: LeaseWalVault) -> None:
        self._vault = vault

    def register_schema(
        self,
        *,
        schema_id: str,
        category_scope: str,
        version_num: int,
        status: str,
        effective_from: str,
        effective_to: str,
        bins: dict[str, list[float] | tuple[float, ...]],
        baseline_stats: dict[str, dict[str, Any]],
        expected_lock_version: int | None = None,
        allow_window_overlap: bool = False,
    ) -> RigFeatureSchema:
        """Validate, check effective window overlaps, and register or update a schema contract."""
        if status not in VALID_SCHEMA_STATUSES:
            raise ValueError(f"INVALID_SCHEMA_STATUS: {status}")
        start_dt = parse_utc_instant(effective_from)
        end_dt = parse_utc_instant(effective_to)
        if start_dt >= end_dt:
            raise ValueError(f"INVALID_EFFECTIVE_WINDOW: {schema_id} start >= end")

        norm_bins = validate_bin_edges(bins)
        digest = compute_schema_digest(
            schema_id=schema_id,
            category_scope=category_scope,
            version_num=version_num,
            bins=norm_bins,
            baseline_stats=baseline_stats,
        )
        candidate = RigFeatureSchema(
            schema_id=schema_id,
            category_scope=category_scope,
            version_num=version_num,
            status=status,
            effective_from=start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            effective_to=end_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            bins=norm_bins,
            baseline_stats=baseline_stats,
            schema_digest=digest,
            lock_version=expected_lock_version or 1,
        )

        if not allow_window_overlap and status != "RETIRED":
            existing = [s for s in self.list_schemas(category_scope) if s.schema_id != schema_id]
            overlaps = detect_window_overlaps(existing + [candidate])
            if overlaps:
                first = overlaps[0]
                raise ValueError(
                    f"{first.reason_code}: {first.left_schema_id} overlaps {first.right_schema_id} "
                    f"[{first.overlap_start}, {first.overlap_end})"
                )

        new_lock = self._vault.upsert_schema(
            schema_id=schema_id,
            category_scope=category_scope,
            version_num=version_num,
            status=status,
            effective_from=candidate.effective_from,
            effective_to=candidate.effective_to,
            bins_json=json.dumps({k: list(v) for k, v in norm_bins.items()}, sort_keys=True),
            baseline_stats_json=json.dumps(baseline_stats, sort_keys=True),
            schema_digest=digest,
            expected_lock_version=expected_lock_version,
        )
        return RigFeatureSchema(
            schema_id=candidate.schema_id,
            category_scope=candidate.category_scope,
            version_num=candidate.version_num,
            status=candidate.status,
            effective_from=candidate.effective_from,
            effective_to=candidate.effective_to,
            bins=candidate.bins,
            baseline_stats=candidate.baseline_stats,
            schema_digest=candidate.schema_digest,
            lock_version=new_lock,
        )

    def promote_schema(self, schema_id: str, expected_lock_version: int) -> SchemaPromotionReceipt:
        """Atomically promote a STAGED/DRAFT schema to ACTIVE with CAS lock check."""
        target = self.get_schema(schema_id)
        if target is None:
            raise KeyError(f"SCHEMA_NOT_FOUND: {schema_id}")
        prev_active = self.get_active_schema(target.category_scope)
        prev_id = prev_active.schema_id if prev_active and prev_active.schema_id != schema_id else None
        mutation = self._vault.promote_schema_atomic(
            schema_id=schema_id,
            category_scope=target.category_scope,
            expected_lock_version=expected_lock_version,
        )
        return SchemaPromotionReceipt(
            schema_id=mutation.schema_id,
            previous_active_id=prev_id,
            new_status=mutation.new_status,
            lock_version=mutation.lock_version,
            wal_seq=mutation.wal_seq,
            schema_digest=mutation.schema_digest,
            invalidated_cache_rows=mutation.invalidated_cache_rows,
        )

    def check_overlaps(self, category_scope: str | None = None) -> list[SchemaOverlapDiagnostic]:
        """Audit existing schemas for half-open UTC effective-window overlaps."""
        return detect_window_overlaps(self.list_schemas(category_scope))

    def list_schemas(self, category_scope: str | None = None) -> list[RigFeatureSchema]:
        """Return all registered schemas optionally filtered by category_scope."""
        return [row_to_schema(row) for row in self._vault.fetch_schemas(category_scope)]

    def get_schema(self, schema_id: str) -> RigFeatureSchema | None:
        """Fetch one schema contract by ID."""
        row = self._vault.fetch_schema(schema_id)
        return row_to_schema(row) if row else None

    def get_active_schema(self, category_scope: str = "all_machinery") -> RigFeatureSchema | None:
        """Return the currently ACTIVE schema for category_scope."""
        for schema in self.list_schemas(category_scope):
            if schema.status == "ACTIVE":
                return schema
        return None

    def get_effective_schema(
        self,
        at_ts_utc: str,
        category_scope: str = "all_machinery",
    ) -> RigFeatureSchema | None:
        """Resolve the unique contract whose half-open UTC window covers at_ts_utc.

        Online framing must only use the version effective at the event timestamp, so a
        contract switch or rollback never makes a frame resolve against the wrong revision.
        """
        return select_effective_schema(
            self.list_schemas(category_scope),
            at_ts_utc,
            category_scope=category_scope,
        )
