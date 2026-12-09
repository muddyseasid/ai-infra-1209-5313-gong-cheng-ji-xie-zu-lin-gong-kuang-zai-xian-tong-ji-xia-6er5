"""SQLite WAL vault for rig feature schemas, cache invalidation logs, priors, and lineage."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


class OptimisticConflictError(RuntimeError):
    """Raised when CAS lock_version validation fails during schema update or promotion."""

    def __init__(self, entity_id: str, expected_version: int, actual_version: int | None) -> None:
        self.entity_id = entity_id
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"STALE_SCHEMA_CONFLICT: {entity_id} expected lock_version={expected_version}, "
            f"actual={actual_version}"
        )


@dataclass(frozen=True)
class WalMutationResult:
    """Result record returned after an atomic WAL mutation."""

    schema_id: str
    new_status: str
    lock_version: int
    wal_seq: int
    schema_digest: str
    invalidated_cache_rows: int = 0


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted with Z suffix."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class LeaseWalVault:
    """Persistent SQLite WAL storage managing schema versions, cache epochs, priors, and lineage."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS rig_schemas (
                    schema_id TEXT PRIMARY KEY,
                    category_scope TEXT NOT NULL,
                    version_num INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    effective_from TEXT NOT NULL,
                    effective_to TEXT NOT NULL,
                    bins_json TEXT NOT NULL,
                    baseline_stats_json TEXT NOT NULL,
                    schema_digest TEXT NOT NULL,
                    lock_version INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS wal_events (
                    wal_seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    schema_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS region_priors (
                    prior_key TEXT PRIMARY KEY,
                    region TEXT NOT NULL,
                    rig_category TEXT NOT NULL,
                    tonnage_band TEXT NOT NULL,
                    prior_utilization REAL NOT NULL,
                    prior_rent_cny REAL NOT NULL,
                    sample_count INTEGER NOT NULL,
                    cutoff_ts TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS feat_cache_entries (
                    cache_key TEXT PRIMARY KEY,
                    config_digest TEXT NOT NULL,
                    schema_id TEXT NOT NULL,
                    frame_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    valid INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS lease_lineage_records (
                    lineage_id TEXT PRIMARY KEY,
                    batch_id TEXT NOT NULL,
                    frame_id TEXT NOT NULL,
                    schema_id TEXT NOT NULL,
                    config_digest TEXT NOT NULL,
                    fallback_used INTEGER NOT NULL,
                    reason_codes_json TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    wal_seq INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def upsert_schema(
        self,
        *,
        schema_id: str,
        category_scope: str,
        version_num: int,
        status: str,
        effective_from: str,
        effective_to: str,
        bins_json: str,
        baseline_stats_json: str,
        schema_digest: str,
        expected_lock_version: int | None = None,
    ) -> int:
        """Insert or CAS-update a schema version row and append a WAL event."""
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT lock_version FROM rig_schemas WHERE schema_id = ?",
                    (schema_id,),
                ).fetchone()
                if existing is None:
                    lock_version = 1
                    conn.execute(
                        """
                        INSERT INTO rig_schemas (
                            schema_id, category_scope, version_num, status,
                            effective_from, effective_to, bins_json, baseline_stats_json,
                            schema_digest, lock_version, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            schema_id,
                            category_scope,
                            version_num,
                            status,
                            effective_from,
                            effective_to,
                            bins_json,
                            baseline_stats_json,
                            schema_digest,
                            lock_version,
                            now,
                        ),
                    )
                else:
                    actual = int(existing["lock_version"])
                    if expected_lock_version is not None and actual != expected_lock_version:
                        raise OptimisticConflictError(schema_id, expected_lock_version, actual)
                    lock_version = actual + 1
                    cur = conn.execute(
                        """
                        UPDATE rig_schemas
                        SET category_scope = ?, version_num = ?, status = ?,
                            effective_from = ?, effective_to = ?, bins_json = ?,
                            baseline_stats_json = ?, schema_digest = ?,
                            lock_version = ?, updated_at = ?
                        WHERE schema_id = ? AND lock_version = ?
                        """,
                        (
                            category_scope,
                            version_num,
                            status,
                            effective_from,
                            effective_to,
                            bins_json,
                            baseline_stats_json,
                            schema_digest,
                            lock_version,
                            now,
                            schema_id,
                            actual,
                        ),
                    )
                    if cur.rowcount != 1:
                        raise OptimisticConflictError(schema_id, actual, None)
                conn.execute(
                    """
                    INSERT INTO wal_events (event_type, schema_id, payload_json, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        "SCHEMA_UPSERT",
                        schema_id,
                        json.dumps({"status": status, "lock_version": lock_version, "digest": schema_digest}),
                        now,
                    ),
                )
                conn.execute("COMMIT")
                return lock_version
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def promote_schema_atomic(
        self,
        *,
        schema_id: str,
        category_scope: str,
        expected_lock_version: int,
    ) -> WalMutationResult:
        """Atomically retire prior ACTIVE schema in scope, promote target to ACTIVE, and invalidate stale cache."""
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                target = conn.execute(
                    "SELECT * FROM rig_schemas WHERE schema_id = ?",
                    (schema_id,),
                ).fetchone()
                if target is None:
                    raise OptimisticConflictError(schema_id, expected_lock_version, None)
                actual_lock = int(target["lock_version"])
                if actual_lock != expected_lock_version:
                    raise OptimisticConflictError(schema_id, expected_lock_version, actual_lock)

                conn.execute(
                    """
                    UPDATE rig_schemas
                    SET status = 'RETIRED', lock_version = lock_version + 1, updated_at = ?
                    WHERE category_scope = ? AND status = 'ACTIVE' AND schema_id != ?
                    """,
                    (now, category_scope, schema_id),
                )
                new_lock = actual_lock + 1
                cur = conn.execute(
                    """
                    UPDATE rig_schemas
                    SET status = 'ACTIVE', lock_version = ?, updated_at = ?
                    WHERE schema_id = ? AND lock_version = ?
                    """,
                    (new_lock, now, schema_id, actual_lock),
                )
                if cur.rowcount != 1:
                    raise OptimisticConflictError(schema_id, expected_lock_version, actual_lock)

                inv_cur = conn.execute(
                    "UPDATE feat_cache_entries SET valid = 0 WHERE schema_id != ? AND valid = 1",
                    (schema_id,),
                )
                wal_cur = conn.execute(
                    """
                    INSERT INTO wal_events (event_type, schema_id, payload_json, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        "SCHEMA_PROMOTED",
                        schema_id,
                        json.dumps(
                            {
                                "category_scope": category_scope,
                                "lock_version": new_lock,
                                "invalidated_cache_rows": inv_cur.rowcount,
                            }
                        ),
                        now,
                    ),
                )
                wal_seq = int(wal_cur.lastrowid or 0)
                conn.execute("COMMIT")
                return WalMutationResult(
                    schema_id=schema_id,
                    new_status="ACTIVE",
                    lock_version=new_lock,
                    wal_seq=wal_seq,
                    schema_digest=str(target["schema_digest"]),
                    invalidated_cache_rows=int(inv_cur.rowcount),
                )
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def fetch_schemas(self, category_scope: str | None = None) -> list[dict[str, Any]]:
        """List schema rows ordered by version_num."""
        with self._connect() as conn:
            if category_scope:
                rows = conn.execute(
                    "SELECT * FROM rig_schemas WHERE category_scope = ? ORDER BY version_num ASC",
                    (category_scope,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM rig_schemas ORDER BY category_scope ASC, version_num ASC"
                ).fetchall()
        return [dict(row) for row in rows]

    def fetch_schema(self, schema_id: str) -> dict[str, Any] | None:
        """Return one schema row by id or None."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM rig_schemas WHERE schema_id = ?", (schema_id,)).fetchone()
        return dict(row) if row else None

    def save_region_prior(
        self,
        *,
        prior_key: str,
        region: str,
        rig_category: str,
        tonnage_band: str,
        prior_utilization: float,
        prior_rent_cny: float,
        sample_count: int,
        cutoff_ts: str,
    ) -> None:
        """Persist or update a regional prior record."""
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO region_priors (
                        prior_key, region, rig_category, tonnage_band,
                        prior_utilization, prior_rent_cny, sample_count, cutoff_ts, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(prior_key) DO UPDATE SET
                        prior_utilization = excluded.prior_utilization,
                        prior_rent_cny = excluded.prior_rent_cny,
                        sample_count = excluded.sample_count,
                        cutoff_ts = excluded.cutoff_ts,
                        updated_at = excluded.updated_at
                    """,
                    (
                        prior_key,
                        region,
                        rig_category,
                        tonnage_band,
                        prior_utilization,
                        prior_rent_cny,
                        sample_count,
                        cutoff_ts,
                        now,
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def fetch_region_priors(self) -> list[dict[str, Any]]:
        """Return all persisted regional priors."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM region_priors ORDER BY prior_key ASC").fetchall()
        return [dict(row) for row in rows]

    def put_cache_entry(
        self,
        *,
        cache_key: str,
        config_digest: str,
        schema_id: str,
        frame_id: str,
        payload_json: str,
    ) -> None:
        """Insert or replace a valid cached feature frame entry."""
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO feat_cache_entries (
                        cache_key, config_digest, schema_id, frame_id, payload_json, valid, created_at
                    ) VALUES (?, ?, ?, ?, ?, 1, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        config_digest = excluded.config_digest,
                        schema_id = excluded.schema_id,
                        payload_json = excluded.payload_json,
                        valid = 1,
                        created_at = excluded.created_at
                    """,
                    (cache_key, config_digest, schema_id, frame_id, payload_json, now),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_cache_entry(self, cache_key: str, expected_digest: str) -> dict[str, Any] | None:
        """Fetch valid cache entry matching both cache_key and config_digest."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM feat_cache_entries
                WHERE cache_key = ? AND config_digest = ? AND valid = 1
                """,
                (cache_key, expected_digest),
            ).fetchone()
        return dict(row) if row else None

    def invalidate_cache_by_digest(self, active_digest: str) -> int:
        """Invalidate all cache rows whose config_digest differs from active_digest."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    "UPDATE feat_cache_entries SET valid = 0 WHERE config_digest != ? AND valid = 1",
                    (active_digest,),
                )
                conn.execute("COMMIT")
                return cur.rowcount
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def append_lineage(
        self,
        *,
        lineage_id: str,
        batch_id: str,
        frame_id: str,
        schema_id: str,
        config_digest: str,
        fallback_used: bool,
        reason_codes: list[str],
        vector: dict[str, Any],
    ) -> int:
        """Write an immutable lineage audit record and corresponding WAL event."""
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                wal_cur = conn.execute(
                    """
                    INSERT INTO wal_events (event_type, schema_id, payload_json, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        "LINEAGE_COMMIT",
                        schema_id,
                        json.dumps({"lineage_id": lineage_id, "frame_id": frame_id, "batch_id": batch_id}),
                        now,
                    ),
                )
                wal_seq = int(wal_cur.lastrowid or 0)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO lease_lineage_records (
                        lineage_id, batch_id, frame_id, schema_id, config_digest,
                        fallback_used, reason_codes_json, vector_json, wal_seq, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        lineage_id,
                        batch_id,
                        frame_id,
                        schema_id,
                        config_digest,
                        1 if fallback_used else 0,
                        json.dumps(reason_codes),
                        json.dumps(vector),
                        wal_seq,
                        now,
                    ),
                )
                conn.execute("COMMIT")
                return wal_seq
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def fetch_lineage(self, batch_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        """Read lineage audit records ordered by WAL sequence."""
        with self._connect() as conn:
            if batch_id:
                rows = conn.execute(
                    """
                    SELECT * FROM lease_lineage_records
                    WHERE batch_id = ?
                    ORDER BY wal_seq DESC LIMIT ?
                    """,
                    (batch_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM lease_lineage_records ORDER BY wal_seq DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(row) for row in rows]

    def fetch_wal_events(self, limit: int = 50) -> list[dict[str, Any]]:
        """Read recent WAL propagation events."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM wal_events ORDER BY wal_seq DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
