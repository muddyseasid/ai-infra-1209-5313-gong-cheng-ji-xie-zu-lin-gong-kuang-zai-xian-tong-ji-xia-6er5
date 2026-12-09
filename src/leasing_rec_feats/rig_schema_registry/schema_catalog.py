"""Schema digesting, bin edge validation, and half-open UTC effective-window overlap checks."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from .contracts import VALID_SCHEMA_STATUSES, RigFeatureSchema, SchemaOverlapDiagnostic


def parse_utc_instant(ts: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string into an aware datetime."""
    text = ts.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def validate_bin_edges(bins: dict[str, list[float] | tuple[float, ...]]) -> dict[str, tuple[float, ...]]:
    """Verify every feature bin boundary list has >= 3 strictly increasing finite edges."""
    if not bins:
        raise ValueError("INVALID_SCHEMA_BINS: schema must define at least one binned feature")
    normalized: dict[str, tuple[float, ...]] = {}
    for feat_name, raw_edges in sorted(bins.items()):
        edges = tuple(float(v) for v in raw_edges)
        if len(edges) < 3:
            raise ValueError(f"INVALID_SCHEMA_BINS: {feat_name} requires at least 3 edges")
        for idx in range(len(edges) - 1):
            if edges[idx] >= edges[idx + 1]:
                raise ValueError(
                    f"NON_MONOTONIC_BINS: {feat_name} edges[{idx}]={edges[idx]} >= edges[{idx + 1}]={edges[idx + 1]}"
                )
        normalized[feat_name] = edges
    return normalized


def compute_schema_digest(
    *,
    schema_id: str,
    category_scope: str,
    version_num: int,
    bins: dict[str, tuple[float, ...]],
    baseline_stats: dict[str, dict[str, Any]],
) -> str:
    """Compute canonical SHA-256 digest of schema contract contents."""
    canonical = {
        "schema_id": schema_id,
        "category_scope": category_scope,
        "version_num": version_num,
        "bins": {k: list(v) for k, v in sorted(bins.items())},
        "baseline_stats": baseline_stats,
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def detect_window_overlaps(schemas: list[RigFeatureSchema]) -> list[SchemaOverlapDiagnostic]:
    """Detect pairwise overlaps among half-open [effective_from, effective_to) UTC windows per scope."""
    by_scope: dict[str, list[RigFeatureSchema]] = {}
    for schema in schemas:
        if schema.status == "RETIRED":
            continue
        start = parse_utc_instant(schema.effective_from)
        end = parse_utc_instant(schema.effective_to)
        if start >= end:
            raise ValueError(f"INVALID_EFFECTIVE_WINDOW: {schema.schema_id} start >= end")
        by_scope.setdefault(schema.category_scope, []).append(schema)

    overlaps: list[SchemaOverlapDiagnostic] = []
    for scope, group in sorted(by_scope.items()):
        ordered = sorted(group, key=lambda s: (parse_utc_instant(s.effective_from), s.schema_id))
        for i in range(len(ordered)):
            s_left = ordered[i]
            l_start = parse_utc_instant(s_left.effective_from)
            l_end = parse_utc_instant(s_left.effective_to)
            for j in range(i + 1, len(ordered)):
                s_right = ordered[j]
                r_start = parse_utc_instant(s_right.effective_from)
                r_end = parse_utc_instant(s_right.effective_to)
                # Half-open intervals [l_start, l_end) and [r_start, r_end) overlap iff max(starts) < min(ends)
                o_start = max(l_start, r_start)
                o_end = min(l_end, r_end)
                if o_start < o_end:
                    overlaps.append(
                        SchemaOverlapDiagnostic(
                            category_scope=scope,
                            left_schema_id=s_left.schema_id,
                            right_schema_id=s_right.schema_id,
                            overlap_start=o_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                            overlap_end=o_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        )
                    )
    return overlaps


def row_to_schema(row: dict[str, Any]) -> RigFeatureSchema:
    """Convert a WAL SQLite dictionary row into a RigFeatureSchema instance."""
    raw_bins = json.loads(row["bins_json"])
    bins = {k: tuple(float(x) for x in v) for k, v in raw_bins.items()}
    baseline_stats = json.loads(row["baseline_stats_json"])
    status = str(row["status"])
    if status not in VALID_SCHEMA_STATUSES:
        raise ValueError(f"INVALID_SCHEMA_STATUS: {status}")
    return RigFeatureSchema(
        schema_id=str(row["schema_id"]),
        category_scope=str(row["category_scope"]),
        version_num=int(row["version_num"]),
        status=status,
        effective_from=str(row["effective_from"]),
        effective_to=str(row["effective_to"]),
        bins=bins,
        baseline_stats=baseline_stats,
        schema_digest=str(row["schema_digest"]),
        lock_version=int(row["lock_version"]),
    )


def select_effective_schema(
    schemas: list[RigFeatureSchema],
    at_ts_utc: str,
    *,
    category_scope: str = "all_machinery",
) -> RigFeatureSchema | None:
    """Return the unique contract whose half-open window [from, to) covers at_ts_utc.

    Contracts that were never live (DRAFT/STAGED) are excluded; ACTIVE and RETIRED contracts
    are both eligible because a RETIRED contract was the effective version during its window
    and must still resolve historical frames correctly after a switch or rollback. The
    half-open interval guarantees two adjacent, non-overlapping versions never both match an
    instant, so resolution always yields exactly one effective version.
    """
    instant = parse_utc_instant(at_ts_utc)
    candidates: list[RigFeatureSchema] = []
    for schema in schemas:
        if schema.status in {"DRAFT", "STAGED"} or schema.category_scope != category_scope:
            continue
        start = parse_utc_instant(schema.effective_from)
        end = parse_utc_instant(schema.effective_to)
        if start <= instant < end:
            candidates.append(schema)
    if not candidates:
        return None
    # Deterministic arbitration: highest version wins, then schema_id for stable tie-breaking.
    candidates.sort(key=lambda s: (s.version_num, s.schema_id), reverse=True)
    return candidates[0]
