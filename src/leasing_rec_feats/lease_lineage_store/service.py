"""End-to-end orchestrator wiring WAL schema upgrades, remapping, gating, priors, cache, and lineage."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from leasing_rec_feats.bucket_compat_shim import BucketCompatShimService
from leasing_rec_feats.core import LeaseWalVault
from leasing_rec_feats.digest_feat_cache import DigestFeatCacheService
from leasing_rec_feats.fleet_wire_decoder import FleetWireDecoderService
from leasing_rec_feats.region_prior_bank import RegionPriorBankService
from leasing_rec_feats.rig_schema_registry import RigSchemaRegistryService, SchemaPromotionReceipt
from leasing_rec_feats.telemetry_drift_gate import TelemetryDriftGateService

from .contracts import BatchInvarianceReport, FeatureBatchResponse, LineageAuditEntry
from .lineage_ledger import compare_single_vs_batch_frames, decode_lineage_rows, record_lineage_frame


class LeaseLineageStoreService:
    """Coordinates all seven leasing recommendation feature modules via DAG service facades."""

    def __init__(self, db_path: str | Path, policy: dict[str, Any]) -> None:
        self.policy = policy
        self.vault = LeaseWalVault(db_path)
        self.decoder = FleetWireDecoderService()
        self.schemas = RigSchemaRegistryService(self.vault)
        self.compat = BucketCompatShimService()
        drift_cfg = policy.get("drift", {})
        self.drift_gate = TelemetryDriftGateService(
            psi_warn=float(drift_cfg.get("psi_warn", 0.15)),
            psi_breach=float(drift_cfg.get("psi_breach", 0.25)),
            ks_breach=float(drift_cfg.get("ks_breach", 0.22)),
            variance_eps=float(drift_cfg.get("variance_eps", 1e-8)),
            ood_cutoff=float(drift_cfg.get("ood_mahalanobis_cutoff", 3.2)),
            min_trust_confidence=float(drift_cfg.get("min_trust_confidence", 0.45)),
        )
        oof_cfg = policy.get("oof", {})
        self.priors = RegionPriorBankService(
            self.vault,
            region_defaults=policy.get("regions", {}),
            smoothing_alpha=float(oof_cfg.get("smoothing_alpha", 12.0)),
            num_folds=int(oof_cfg.get("num_folds", 5)),
        )
        cache_cfg = policy.get("cache", {})
        self.cache = DigestFeatCacheService(
            self.vault,
            code_version=str(policy.get("code_version", "2026.12.01")),
            max_entries=int(cache_cfg.get("max_entries", 2048)),
        )

    def bootstrap_schemas(self, schema_defs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Register initial schemas if not already persisted."""
        registered: list[dict[str, Any]] = []
        for item in schema_defs:
            existing = self.schemas.get_schema(str(item["schema_id"]))
            if existing is not None:
                registered.append(existing.to_dict())
                continue
            created = self.schemas.register_schema(
                schema_id=str(item["schema_id"]),
                category_scope=str(item.get("category_scope", "all_machinery")),
                version_num=int(item["version_num"]),
                status=str(item["status"]),
                effective_from=str(item["effective_from"]),
                effective_to=str(item["effective_to"]),
                bins=item["bins"],
                baseline_stats=item["baseline_stats"],
            )
            registered.append(created.to_dict())
        return registered

    def upgrade_schema_and_propagate(
        self,
        *,
        schema_id: str,
        expected_lock_version: int,
        cutoff_ts_utc: str,
        training_payloads: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Promote schema via WAL CAS, invalidate digest cache, and refresh regional prior bank."""
        receipt: SchemaPromotionReceipt = self.schemas.promote_schema(schema_id, expected_lock_version)
        active = self.schemas.get_schema(schema_id)
        if active is None:
            raise KeyError(f"SCHEMA_NOT_FOUND: {schema_id}")

        if training_payloads:
            decoded_batch = self.decoder.decode_batch("prior-refresh", training_payloads)
            self.priors.refresh_priors(decoded_batch.frames, cutoff_ts_utc)

        active_digest = self.cache.compute_active_digest(
            active,
            self.policy,
            region_bank_epoch=cutoff_ts_utc,
        )
        eviction = self.cache.invalidate_on_upgrade(active_digest)
        eviction["wal_evicted"] = eviction["wal_evicted"] + receipt.invalidated_cache_rows
        return {
            "promotion": {
                "schema_id": receipt.schema_id,
                "previous_active_id": receipt.previous_active_id,
                "new_status": receipt.new_status,
                "lock_version": receipt.lock_version,
                "wal_seq": receipt.wal_seq,
                "schema_digest": receipt.schema_digest,
            },
            "active_config_digest": active_digest,
            "cache_invalidation": eviction,
        }

    def build_feature_frames(
        self,
        *,
        batch_id: str,
        raw_frames: list[dict[str, Any]],
        cutoff_ts_utc: str,
        target_schema_id: str | None = None,
        source_schema_id: str | None = None,
        persist_lineage: bool = True,
    ) -> FeatureBatchResponse:
        """Execute full feature compatibility, gating, fallback, caching, and lineage commit."""
        active_schema = (
            self.schemas.get_schema(target_schema_id)
            if target_schema_id
            else self.schemas.get_active_schema("all_machinery")
        )
        if active_schema is None:
            raise RuntimeError("NO_ACTIVE_SCHEMA")
        source_schema = self.schemas.get_schema(source_schema_id) if source_schema_id else None

        decoded_batch = self.decoder.decode_batch(batch_id, raw_frames)
        priors_bank = self.priors.load_priors()
        if any(f.split_tag == "train" and f.event_ts_utc < cutoff_ts_utc for f in decoded_batch.frames):
            priors_bank = self.priors.refresh_priors(decoded_batch.frames, cutoff_ts_utc)

        config_digest = self.cache.compute_active_digest(
            active_schema,
            self.policy,
            region_bank_epoch=cutoff_ts_utc,
        )
        compat_plan = (
            self.compat.build_compat_plan(source_schema, active_schema)
            if source_schema is not None
            else None
        )

        aligned_list = []
        assembled_dicts: list[dict[str, Any]] = []
        wal_seqs: list[int] = []
        cache_hits = 0
        cache_misses = 0
        fallback_count = 0

        for frame in decoded_batch.frames:
            aligned = self.compat.align_frame(
                frame,
                active_schema,
                source_schema=source_schema,
                plan=compat_plan,
            )
            aligned_list.append(aligned)
            raw_sig = self.cache.build_frame_signature(aligned)
            lookup = self.cache.lookup(
                frame_id=frame.frame_id,
                rig_id=frame.rig_id,
                config_digest=config_digest,
                raw_signature=raw_sig,
            )
            if lookup.hit and lookup.frame is not None:
                cache_hits += 1
                final_frame = lookup.frame
            else:
                cache_misses += 1
                gate = self.drift_gate.gate_frame(frame, aligned, active_schema)
                backfilled = self.priors.resolve_fallback(frame, gate, priors=priors_bank)
                final_frame = self.cache.store(
                    aligned=aligned,
                    gate=gate,
                    backfilled=backfilled,
                    config_digest=config_digest,
                    raw_signature=raw_sig,
                )

            if final_frame.fallback_used:
                fallback_count += 1
            assembled_dicts.append(final_frame.to_dict())
            if persist_lineage:
                entry = record_lineage_frame(self.vault, batch_id, final_frame)
                wal_seqs.append(entry.wal_seq)

        drift_summary: dict[str, dict[str, Any]] = {}
        for feat_name in sorted(active_schema.bins):
            dm = self.drift_gate.evaluate_feature_drift(feat_name, aligned_list, active_schema)
            drift_summary[feat_name] = {
                "sample_count": dm.sample_count,
                "psi": dm.psi,
                "ks_stat": dm.ks_stat,
                "drift_status": dm.drift_status,
                "reason_codes": list(dm.reason_codes),
            }

        return FeatureBatchResponse(
            batch_id=batch_id,
            active_schema_id=active_schema.schema_id,
            config_digest=config_digest,
            frames=tuple(assembled_dicts),
            drift_summary=drift_summary,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            fallback_count=fallback_count,
            wal_sequences=tuple(wal_seqs),
        )

    def verify_batch_invariance(
        self,
        *,
        batch_id: str,
        raw_frames: list[dict[str, Any]],
        cutoff_ts_utc: str,
    ) -> BatchInvarianceReport:
        """Verify batch=1 execution produces identical frames to mixed-batch execution."""
        mixed = self.build_feature_frames(
            batch_id=f"{batch_id}-mixed",
            raw_frames=raw_frames,
            cutoff_ts_utc=cutoff_ts_utc,
            persist_lineage=False,
        )
        singles: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_frames):
            one = self.build_feature_frames(
                batch_id=f"{batch_id}-single-{idx}",
                raw_frames=[item],
                cutoff_ts_utc=cutoff_ts_utc,
                persist_lineage=False,
            )
            singles.extend(one.frames)
        return compare_single_vs_batch_frames(batch_id, singles, mixed.frames)

    def list_lineage(self, batch_id: str | None = None, limit: int = 100) -> list[LineageAuditEntry]:
        """Retrieve committed lineage audit records from LeaseWalVault."""
        return decode_lineage_rows(self.vault.fetch_lineage(batch_id=batch_id, limit=limit))
