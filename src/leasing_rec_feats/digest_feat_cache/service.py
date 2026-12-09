"""Service facade for digest-keyed feature caching and WAL schema-upgrade invalidation."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from leasing_rec_feats.bucket_compat_shim.contracts import AlignedBucketFeature
from leasing_rec_feats.core import LeaseWalVault
from leasing_rec_feats.region_prior_bank.contracts import BackfilledFeatureFrame
from leasing_rec_feats.rig_schema_registry.contracts import RigFeatureSchema
from leasing_rec_feats.telemetry_drift_gate.contracts import TelemetryGateDecision

from .contracts import CacheLookupResult, FeatureStageEdge, RecommendedFeatureFrame
from .digest_cache import BoundedDigestCache, build_cache_key, compute_config_digest, validate_feature_stage_dag

DEFAULT_PIPELINE_EDGES = (
    FeatureStageEdge("fleet_wire_decoder", "bucket_compat_shim"),
    FeatureStageEdge("rig_schema_registry", "bucket_compat_shim"),
    FeatureStageEdge("bucket_compat_shim", "telemetry_drift_gate"),
    FeatureStageEdge("telemetry_drift_gate", "region_prior_bank"),
    FeatureStageEdge("region_prior_bank", "digest_feat_cache"),
    FeatureStageEdge("digest_feat_cache", "lease_lineage_store"),
)


class DigestFeatCacheService:
    """Manages config-digest bound feature caching backed by LeaseWalVault."""

    def __init__(
        self,
        vault: LeaseWalVault,
        *,
        code_version: str = "2026.12.01",
        max_entries: int = 2048,
        memory_entries: int | None = None,
    ) -> None:
        self._vault = vault
        self._code_version = code_version
        # The durable cache lives in WAL; the in-memory layer is only a hot sub-batch window,
        # so its cap tracks the framing window rather than total stream length. This keeps peak
        # memory bounded by chunk size even for arbitrarily large online batches.
        self._mem_cap = int(memory_entries) if memory_entries else min(256, max(64, max_entries))
        self._mem = BoundedDigestCache(max_entries=self._mem_cap)
        self.stage_order = validate_feature_stage_dag(DEFAULT_PIPELINE_EDGES)

    def verify_stage_dag(self, edges: Sequence[FeatureStageEdge]) -> tuple[str, ...]:
        """Validate custom feature stage DAG edges for cycles."""
        return validate_feature_stage_dag(edges)

    def compute_active_digest(
        self,
        schema: RigFeatureSchema,
        policy_payload: dict[str, Any],
        region_bank_epoch: str,
    ) -> str:
        """Compute active config digest incorporating schema, policy, and regional epoch."""
        return compute_config_digest(
            code_version=self._code_version,
            schema_id=schema.schema_id,
            schema_digest=schema.schema_digest,
            policy_payload=policy_payload,
            region_bank_epoch=region_bank_epoch,
        )

    def build_frame_signature(self, aligned: AlignedBucketFeature) -> str:
        """Compute deterministic digest of input scalar features for cache key uniqueness."""
        encoded = json.dumps(aligned.scalar_features, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]

    def lookup(
        self,
        *,
        frame_id: str,
        rig_id: str,
        config_digest: str,
        raw_signature: str,
    ) -> CacheLookupResult:
        """Look up a cached RecommendedFeatureFrame, rejecting any mismatched digest."""
        key = build_cache_key(frame_id, rig_id, config_digest, raw_signature)
        mem_hit = self._mem.get(key, config_digest)
        if mem_hit is not None:
            return CacheLookupResult(
                hit=True,
                cache_key=key,
                config_digest=config_digest,
                frame=RecommendedFeatureFrame.from_dict(mem_hit),
                status_code="CACHE_HIT_MEMORY",
            )
        db_row = self._vault.get_cache_entry(key, config_digest)
        if db_row is not None:
            payload = json.loads(str(db_row["payload_json"]))
            self._mem.put(key, config_digest, payload)
            return CacheLookupResult(
                hit=True,
                cache_key=key,
                config_digest=config_digest,
                frame=RecommendedFeatureFrame.from_dict(payload),
                status_code="CACHE_HIT_WAL",
            )
        return CacheLookupResult(
            hit=False,
            cache_key=key,
            config_digest=config_digest,
            frame=None,
            status_code="CACHE_MISS",
        )

    def lookup_many(
        self,
        requests: Sequence[tuple[str, str, str, str]],
    ) -> dict[str, CacheLookupResult]:
        """Batch cache lookup for (frame_id, rig_id, raw_signature, config_digest) quadruples.

        One WAL round trip serves the whole sub-batch; in-memory hits are served first and
        never hit SQLite. Each key embeds its own config digest, so frames resolved against
        different effective contracts never collide. Results are keyed by frame_id and are
        identical frame-by-frame to the single-frame lookup path.
        """
        keys: list[tuple[str, str]] = []
        meta: dict[str, tuple[str, str, str, str]] = {}
        for frame_id, rig_id, raw_signature, digest in requests:
            key = build_cache_key(frame_id, rig_id, digest, raw_signature)
            meta[key] = (frame_id, rig_id, raw_signature, digest)
            keys.append((key, digest))

        results: dict[str, CacheLookupResult] = {}
        db_needed: list[tuple[str, str]] = []
        for key, digest in keys:
            mem_hit = self._mem.get(key, digest)
            if mem_hit is not None:
                frame_id = meta[key][0]
                results[frame_id] = CacheLookupResult(
                    hit=True,
                    cache_key=key,
                    config_digest=digest,
                    frame=RecommendedFeatureFrame.from_dict(mem_hit),
                    status_code="CACHE_HIT_MEMORY",
                )
            else:
                db_needed.append((key, digest))

        for key, payload_row in self._vault.get_cache_entries_bulk(db_needed).items():
            digest = meta[key][3]
            payload = json.loads(str(payload_row["payload_json"]))
            self._mem.put(key, digest, payload)
            frame_id = meta[key][0]
            results[frame_id] = CacheLookupResult(
                hit=True,
                cache_key=key,
                config_digest=digest,
                frame=RecommendedFeatureFrame.from_dict(payload),
                status_code="CACHE_HIT_WAL",
            )
        return results

    def store_many(self, entries: Sequence[dict[str, Any]]) -> None:
        """Persist multiple assembled frames to memory LRU and WAL in one transaction."""
        wal_rows: list[dict[str, Any]] = []
        for entry in entries:
            frame: RecommendedFeatureFrame = entry["frame"]
            config_digest = str(entry["config_digest"])
            raw_signature = str(entry["raw_signature"])
            key = build_cache_key(frame.frame_id, frame.rig_id, config_digest, raw_signature)
            payload = frame.to_dict()
            self._mem.put(key, config_digest, payload)
            wal_rows.append(
                {
                    "cache_key": key,
                    "config_digest": config_digest,
                    "schema_id": frame.schema_id,
                    "frame_id": frame.frame_id,
                    "payload_json": json.dumps(payload, sort_keys=True),
                }
            )
        self._vault.put_cache_entries_bulk(wal_rows)

    def store(
        self,
        *,
        aligned: AlignedBucketFeature,
        gate: TelemetryGateDecision,
        backfilled: BackfilledFeatureFrame,
        config_digest: str,
        raw_signature: str,
        persist: bool = True,
    ) -> RecommendedFeatureFrame:
        """Assemble and persist a RecommendedFeatureFrame bound to config_digest.

        With ``persist=False`` the frame is only placed in the in-memory LRU so the caller can
        batch the WAL write via store_many, avoiding one transaction per frame.
        """
        combined_reasons = tuple(sorted(set(aligned.reason_codes) | set(gate.reason_codes) | set(backfilled.reason_codes)))
        frame = RecommendedFeatureFrame(
            frame_id=aligned.frame_id,
            rig_id=aligned.rig_id,
            schema_id=aligned.target_schema_id,
            config_digest=config_digest,
            region=backfilled.region,
            rig_category=backfilled.rig_category,
            tonnage_band=backfilled.tonnage_band,
            bucket_indices=aligned.bucket_indices,
            bucket_weights=aligned.bucket_weights,
            utilization_final=backfilled.utilization_final,
            hydraulic_bar_final=backfilled.hydraulic_bar_final,
            prior_rent_cny=backfilled.prior_rent_cny,
            trust_confidence=backfilled.trust_confidence,
            fallback_used=backfilled.fallback_used,
            fallback_tier=backfilled.fallback_tier,
            reason_codes=combined_reasons,
        )
        key = build_cache_key(frame.frame_id, frame.rig_id, config_digest, raw_signature)
        payload = frame.to_dict()
        self._mem.put(key, config_digest, payload)
        if persist:
            self._vault.put_cache_entry(
                cache_key=key,
                config_digest=config_digest,
                schema_id=frame.schema_id,
                frame_id=frame.frame_id,
                payload_json=json.dumps(payload, sort_keys=True),
            )
        return frame

    def invalidate_on_upgrade(self, active_digest: str) -> dict[str, int]:
        """Invalidate both in-memory and SQLite WAL cache rows not matching active_digest."""
        mem_evicted = self._mem.invalidate_except(active_digest)
        db_evicted = self._vault.invalidate_cache_by_digest(active_digest)
        return {"memory_evicted": mem_evicted, "wal_evicted": db_evicted}
