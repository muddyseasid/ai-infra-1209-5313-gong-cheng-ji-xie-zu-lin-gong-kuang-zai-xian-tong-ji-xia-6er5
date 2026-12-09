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
    ) -> None:
        self._vault = vault
        self._code_version = code_version
        self._mem = BoundedDigestCache(max_entries=max_entries)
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

    def store(
        self,
        *,
        aligned: AlignedBucketFeature,
        gate: TelemetryGateDecision,
        backfilled: BackfilledFeatureFrame,
        config_digest: str,
        raw_signature: str,
    ) -> RecommendedFeatureFrame:
        """Assemble and persist a RecommendedFeatureFrame bound to config_digest."""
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
