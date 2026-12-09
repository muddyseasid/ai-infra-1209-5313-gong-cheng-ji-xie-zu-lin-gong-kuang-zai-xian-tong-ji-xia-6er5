"""End-to-end orchestrator: streaming sub-batch framing, frozen-version framing, WAL lineage."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from leasing_rec_feats.bucket_compat_shim import BucketCompatShimService
from leasing_rec_feats.core import LeaseWalVault
from leasing_rec_feats.digest_feat_cache import DigestFeatCacheService
from leasing_rec_feats.fleet_wire_decoder import FleetWireDecoderService
from leasing_rec_feats.region_prior_bank import RegionPriorBankService
from leasing_rec_feats.rig_schema_registry import RigSchemaRegistryService, SchemaPromotionReceipt
from leasing_rec_feats.rig_schema_registry.contracts import RigFeatureSchema
from leasing_rec_feats.telemetry_drift_gate import TelemetryDriftGateService
from leasing_rec_feats.telemetry_drift_gate.drift_monitor import StreamingDriftAccumulator

from .contracts import BatchInvarianceReport, FeatureBatchResponse, LineageAuditEntry
from .framing_planner import FramingPolicy, PlannedSubBatch, plan_sub_batches
from .lineage_ledger import build_lineage_records, compare_single_vs_batch_frames, decode_lineage_rows

DEFAULT_FRAMING = FramingPolicy()


class LeaseLineageStoreService:
    """Coordinates the seven leasing feature modules via DAG service facades.

    Online framing is read-only with respect to the prior bank and schema registry: it loads a
    frozen prior snapshot once, resolves the contract version effective at each event timestamp,
    and processes sub-batches independently. Therefore a frame's output is identical whether it
    runs alone, in a large mixed batch, or after arbitrary reordering/splitting.
    """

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
        framing_cfg = policy.get("framing", {})
        framing_max_frames = int(framing_cfg.get("max_frames", DEFAULT_FRAMING.max_frames))
        configured_mem = cache_cfg.get("memory_entries")
        memory_entries = int(configured_mem) if configured_mem else min(256, max(64, framing_max_frames))
        self.cache = DigestFeatCacheService(
            self.vault,
            code_version=str(policy.get("code_version", "2026.12.01")),
            max_entries=int(cache_cfg.get("max_entries", 2048)),
            memory_entries=memory_entries,
        )
        self.framing_policy = FramingPolicy(
            max_frames=framing_max_frames,
            max_bytes=int(framing_cfg.get("max_bytes", DEFAULT_FRAMING.max_bytes)),
            max_head_wait_ms=int(framing_cfg.get("max_head_wait_ms", DEFAULT_FRAMING.max_head_wait_ms)),
            target_bytes=int(framing_cfg.get("target_bytes", DEFAULT_FRAMING.target_bytes)),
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

    def _resolve_schema(
        self,
        frame_ts: str,
        target_schema_id: str | None,
        *,
        effective_at_ts: bool,
    ) -> RigFeatureSchema:
        """Resolve the contract a frame must be framed against.

        Explicit target always wins. When ``effective_at_ts`` is set, the unique contract
        whose half-open UTC window covers the frame event time is used, so a contract switch
        or rollback only ever applies the version actually effective at that instant.
        Otherwise the currently ACTIVE contract is used (legacy default).
        """
        if target_schema_id:
            schema = self.schemas.get_schema(target_schema_id)
            if schema is None:
                raise RuntimeError(f"NO_TARGET_SCHEMA: {target_schema_id}")
            return schema
        if effective_at_ts:
            effective = self.schemas.get_effective_schema(frame_ts)
            if effective is not None:
                return effective
        active = self.schemas.get_active_schema("all_machinery")
        if active is None:
            raise RuntimeError("NO_ACTIVE_SCHEMA")
        return active

    def _process_sub_batch(
        self,
        *,
        batch_id: str,
        sub: PlannedSubBatch,
        sub_raw: list[dict[str, Any]],
        cutoff_ts_utc: str,
        target_schema_id: str | None,
        source_schema: RigFeatureSchema | None,
        priors_bank: dict[str, Any],
        effective_at_ts: bool,
        persist_lineage: bool,
        drift_accumulators: dict[str, StreamingDriftAccumulator],
        resolved_versions: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        """Run one sub-batch through the frozen per-frame pipeline and release its buffers.

        All per-frame work (alignment, gating, fallback, cache, lineage) happens here against
        frozen contract statistics and a read-only prior snapshot. Nothing in this method reads
        or writes state derived from sibling sub-batches, which is what guarantees the batch=1
        invariance under arbitrary reordering or splitting.
        """
        decoded = self.decoder.decode_batch(f"{batch_id}#sb{sub.index}", sub_raw)

        # Resolve each frame's contract exactly once. The immutable RigFeatureSchema reference
        # is reused for the whole sub-batch, so a concurrent promotion between calls cannot make
        # the two loops disagree (which previously raised a KeyError on the digest/plan dicts).
        schema_for_frame: dict[str, RigFeatureSchema] = {}
        schema_by_id: dict[str, RigFeatureSchema] = {}
        digest_by_schema: dict[str, str] = {}
        for frame in decoded.frames:
            schema = self._resolve_schema(
                frame.event_ts_utc, target_schema_id, effective_at_ts=effective_at_ts
            )
            schema_for_frame[frame.frame_id] = schema
            schema_by_id[schema.schema_id] = schema
            digest_by_schema.setdefault(
                schema.schema_id,
                self.cache.compute_active_digest(
                    schema, self.policy, region_bank_epoch=cutoff_ts_utc
                ),
            )
        compat_plans = {
            sid: (
                self.compat.build_compat_plan(source_schema, schema)
                if source_schema is not None
                else None
            )
            for sid, schema in schema_by_id.items()
        }

        aligned_requests = []
        aligned_by_id: dict[str, Any] = {}
        for frame in decoded.frames:
            schema = schema_for_frame[frame.frame_id]
            aligned = self.compat.align_frame(
                frame,
                schema,
                source_schema=source_schema,
                plan=compat_plans[schema.schema_id],
            )
            aligned_by_id[frame.frame_id] = (frame, aligned, schema)
            aligned_requests.append(
                (frame.frame_id, frame.rig_id, self.cache.build_frame_signature(aligned))
            )
            drift_accumulators.setdefault(schema.schema_id, StreamingDriftAccumulator(schema)).add(aligned)
            resolved_versions.setdefault(
                schema.schema_id,
                {
                    "schema_id": schema.schema_id,
                    "lock_version": schema.lock_version,
                    "effective_from": schema.effective_from,
                    "effective_to": schema.effective_to,
                },
            )

        lookup_requests = [
            (frame_id, rig_id, raw_sig, digest_by_schema[aligned_by_id[frame_id][2].schema_id])
            for frame_id, rig_id, raw_sig in aligned_requests
        ]
        lookups = self.cache.lookup_many(lookup_requests)
        pending: list[dict[str, Any]] = []
        final_frames: dict[str, Any] = {}
        cache_hits = 0
        cache_misses = 0
        for frame_id, _rig_id, raw_sig in aligned_requests:
            frame, aligned, schema = aligned_by_id[frame_id]
            digest = digest_by_schema[schema.schema_id]
            hit = lookups.get(frame_id)
            if hit is not None and hit.hit and hit.frame is not None:
                cache_hits += 1
                final_frames[frame_id] = hit.frame
            else:
                cache_misses += 1
                gate = self.drift_gate.gate_frame(frame, aligned, schema)
                backfilled = self.priors.resolve_fallback(frame, gate, priors=priors_bank)
                final_frames[frame_id] = self.cache.store(
                    aligned=aligned,
                    gate=gate,
                    backfilled=backfilled,
                    config_digest=digest,
                    raw_signature=raw_sig,
                    persist=False,
                )
                pending.append(
                    {"frame": final_frames[frame_id], "config_digest": digest, "raw_signature": raw_sig}
                )
        if pending:
            self.cache.store_many(pending)

        frame_dicts: list[dict[str, Any]] = []
        lineage_payloads = []
        fallback_count = 0
        for frame in decoded.frames:
            final_frame = final_frames[frame.frame_id]
            if final_frame.fallback_used:
                fallback_count += 1
            frame_dicts.append(final_frame.to_dict())
            _, _, schema = aligned_by_id[frame.frame_id]
            if persist_lineage:
                lineage_payloads.append(
                    (final_frame, schema.lock_version, schema.effective_from, schema.effective_to)
                )

        wal_seqs: list[int] = []
        if persist_lineage and lineage_payloads:
            wal_seqs = self.vault.append_lineage_bulk(build_lineage_records(batch_id, lineage_payloads))

        first_schema = schema_for_frame[decoded.frames[0].frame_id]
        return {
            "frames": frame_dicts,
            "wal_sequences": wal_seqs,
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "fallback_count": fallback_count,
            "primary_schema_id": first_schema.schema_id,
            "primary_digest": digest_by_schema[first_schema.schema_id],
        }

    def iter_feature_sub_batches(
        self,
        *,
        batch_id: str,
        raw_frames: list[dict[str, Any]],
        cutoff_ts_utc: str,
        target_schema_id: str | None = None,
        source_schema_id: str | None = None,
        framing_policy: FramingPolicy | None = None,
        effective_at_ts: bool = False,
        persist_lineage: bool = True,
    ):
        """Yield one sub-batch result at a time, retaining only the current sub-batch in memory.

        This is the bounded-memory online path: decoded/aligned/assembled buffers are released
        when each sub-batch completes, so peak memory depends on sub-batch size rather than total
        stream length. Drift accumulators are fixed-size histograms that survive across yields.
        """
        if not raw_frames:
            raise ValueError("EMPTY_BATCH: raw_frames must contain at least one frame")
        policy = framing_policy or self.framing_policy
        plan = plan_sub_batches(raw_frames, policy)
        source_schema = self.schemas.get_schema(source_schema_id) if source_schema_id else None
        priors_bank = self.priors.load_priors()
        drift_accumulators: dict[str, StreamingDriftAccumulator] = {}
        resolved_versions: dict[str, dict[str, Any]] = {}

        for sub in plan:
            sub_raw = [raw_frames[pos] for pos in sub.frame_positions]
            result = self._process_sub_batch(
                batch_id=batch_id,
                sub=sub,
                sub_raw=sub_raw,
                cutoff_ts_utc=cutoff_ts_utc,
                target_schema_id=target_schema_id,
                source_schema=source_schema,
                priors_bank=priors_bank,
                effective_at_ts=effective_at_ts,
                persist_lineage=persist_lineage,
                drift_accumulators=drift_accumulators,
                resolved_versions=resolved_versions,
            )
            result["sub_batch"] = sub
            yield result

    def build_feature_frames(
        self,
        *,
        batch_id: str,
        raw_frames: list[dict[str, Any]],
        cutoff_ts_utc: str,
        target_schema_id: str | None = None,
        source_schema_id: str | None = None,
        persist_lineage: bool = True,
        framing_policy: FramingPolicy | None = None,
        effective_at_ts: bool = False,
    ) -> FeatureBatchResponse:
        """Aggregate the streaming sub-batch path into one FeatureBatchResponse."""
        if not raw_frames:
            raise ValueError("EMPTY_BATCH: raw_frames must contain at least one frame")
        policy = framing_policy or self.framing_policy
        plan = plan_sub_batches(raw_frames, policy)

        assembled_dicts: list[dict[str, Any]] = []
        wal_seqs: list[int] = []
        cache_hits = 0
        cache_misses = 0
        fallback_count = 0
        primary_schema_id = ""
        primary_digest = ""
        drift_accumulators: dict[str, StreamingDriftAccumulator] = {}
        resolved_versions: dict[str, dict[str, Any]] = {}
        source_schema = self.schemas.get_schema(source_schema_id) if source_schema_id else None
        priors_bank = self.priors.load_priors()

        for sub in plan:
            sub_raw = [raw_frames[pos] for pos in sub.frame_positions]
            result = self._process_sub_batch(
                batch_id=batch_id,
                sub=sub,
                sub_raw=sub_raw,
                cutoff_ts_utc=cutoff_ts_utc,
                target_schema_id=target_schema_id,
                source_schema=source_schema,
                priors_bank=priors_bank,
                effective_at_ts=effective_at_ts,
                persist_lineage=persist_lineage,
                drift_accumulators=drift_accumulators,
                resolved_versions=resolved_versions,
            )
            assembled_dicts.extend(result["frames"])
            wal_seqs.extend(result["wal_sequences"])
            cache_hits += result["cache_hits"]
            cache_misses += result["cache_misses"]
            fallback_count += result["fallback_count"]
            if not primary_schema_id:
                primary_schema_id = result["primary_schema_id"]
                primary_digest = result["primary_digest"]

        all_schemas = self.schemas.list_schemas()
        multi_schema = len(drift_accumulators) > 1
        drift_summary: dict[str, dict[str, Any]] = {}
        for sid, accumulator in drift_accumulators.items():
            schema = next(s for s in all_schemas if s.schema_id == sid)
            snapshot = accumulator.snapshot(
                psi_warn=self.drift_gate.psi_warn,
                psi_breach=self.drift_gate.psi_breach,
                ks_breach=self.drift_gate.ks_breach,
            )
            for feat_name, dm in snapshot.items():
                # Keep plain feature keys for the common single-contract case; namespace only
                # when a request spans multiple effective contracts to avoid key collisions.
                key = f"{sid}.{feat_name}" if multi_schema else feat_name
                drift_summary[key] = {
                    "schema_id": sid,
                    "sample_count": dm.sample_count,
                    "psi": dm.psi,
                    "ks_stat": dm.ks_stat,
                    "drift_status": dm.drift_status,
                    "reason_codes": list(dm.reason_codes),
                }

        return FeatureBatchResponse(
            batch_id=batch_id,
            active_schema_id=primary_schema_id,
            config_digest=primary_digest,
            frames=tuple(assembled_dicts),
            drift_summary=drift_summary,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            fallback_count=fallback_count,
            wal_sequences=tuple(wal_seqs),
            sub_batch_count=len(plan),
            sub_batch_plan=tuple(
                {
                    "index": sub.index,
                    "frame_count": len(sub.frame_positions),
                    "estimated_bytes": sub.estimated_bytes,
                    "max_head_wait_ms": sub.max_head_wait_ms,
                    "split_reasons": list(sub.split_reasons),
                }
                for sub in plan
            ),
            resolved_versions=tuple(resolved_versions[sid] for sid in sorted(resolved_versions)),
        )

    def verify_batch_invariance(
        self,
        *,
        batch_id: str,
        raw_frames: list[dict[str, Any]],
        cutoff_ts_utc: str,
        target_schema_id: str | None = None,
        source_schema_id: str | None = None,
        effective_at_ts: bool = False,
        framing_policy: FramingPolicy | None = None,
    ) -> BatchInvarianceReport:
        """Verify batch=1 execution produces identical frames to mixed-batch execution."""
        mixed = self.build_feature_frames(
            batch_id=f"{batch_id}-mixed",
            raw_frames=raw_frames,
            cutoff_ts_utc=cutoff_ts_utc,
            target_schema_id=target_schema_id,
            source_schema_id=source_schema_id,
            effective_at_ts=effective_at_ts,
            framing_policy=framing_policy,
            persist_lineage=False,
        )
        singles: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_frames):
            one = self.build_feature_frames(
                batch_id=f"{batch_id}-single-{idx}",
                raw_frames=[item],
                cutoff_ts_utc=cutoff_ts_utc,
                target_schema_id=target_schema_id,
                source_schema_id=source_schema_id,
                effective_at_ts=effective_at_ts,
                framing_policy=framing_policy,
                persist_lineage=False,
            )
            singles.extend(one.frames)
        return compare_single_vs_batch_frames(batch_id, singles, mixed.frames)

    def verify_reorder_and_split_invariance(
        self,
        *,
        batch_id: str,
        raw_frames: list[dict[str, Any]],
        cutoff_ts_utc: str,
        permutations: list[list[int]] | None = None,
        split_sizes: list[int] | None = None,
        target_schema_id: str | None = None,
        source_schema_id: str | None = None,
        effective_at_ts: bool = False,
    ) -> dict[str, Any]:
        """Prove per-frame outputs are invariant under reorder and arbitrary sub-batch splits.

        The reference is every frame recomputed independently (batch=1), which exercises the
        full pipeline without any cross-frame state. Every permutation and every partition is
        then compared back to the reference by frame_id, so a hidden batch coupling cannot hide
        behind cache hits.
        """
        from .lineage_ledger import compare_frames_by_identity

        reference: dict[str, dict[str, Any]] = {}
        for idx, item in enumerate(raw_frames):
            one = self.build_feature_frames(
                batch_id=f"{batch_id}-ref-{idx}",
                raw_frames=[item],
                cutoff_ts_utc=cutoff_ts_utc,
                target_schema_id=target_schema_id,
                source_schema_id=source_schema_id,
                effective_at_ts=effective_at_ts,
                persist_lineage=False,
            )
            reference[one.frames[0]["frame_id"]] = one.frames[0]
        ref_frames = list(reference.values())

        checks: dict[str, dict[str, Any]] = {}

        # Reorder permutations, including caller-supplied and a deterministic reversal.
        perms = permutations or []
        perms.append(list(reversed(range(len(raw_frames)))))
        for p_idx, perm in enumerate(perms):
            reordered = [raw_frames[i] for i in perm]
            out = self.build_feature_frames(
                batch_id=f"{batch_id}-reorder-{p_idx}",
                raw_frames=reordered,
                cutoff_ts_utc=cutoff_ts_utc,
                target_schema_id=target_schema_id,
                source_schema_id=source_schema_id,
                effective_at_ts=effective_at_ts,
                persist_lineage=False,
            )
            checks[f"reorder_{p_idx}"] = compare_frames_by_identity(ref_frames, list(out.frames))

        # Arbitrary partitions processed as independent sub-batch calls.
        sizes = split_sizes or [1, max(1, len(raw_frames) // 3), max(1, len(raw_frames) // 2)]
        split_frames: list[dict[str, Any]] = []
        cursor = 0
        chunk_idx = 0
        for size in sizes:
            if cursor >= len(raw_frames):
                break
            piece = raw_frames[cursor : cursor + size]
            cursor += size
            out = self.build_feature_frames(
                batch_id=f"{batch_id}-split-{chunk_idx}",
                raw_frames=piece,
                cutoff_ts_utc=cutoff_ts_utc,
                target_schema_id=target_schema_id,
                source_schema_id=source_schema_id,
                effective_at_ts=effective_at_ts,
                persist_lineage=False,
            )
            split_frames.extend(out.frames)
            chunk_idx += 1
        if cursor < len(raw_frames):
            out = self.build_feature_frames(
                batch_id=f"{batch_id}-split-tail",
                raw_frames=raw_frames[cursor:],
                cutoff_ts_utc=cutoff_ts_utc,
                target_schema_id=target_schema_id,
                source_schema_id=source_schema_id,
                effective_at_ts=effective_at_ts,
                persist_lineage=False,
            )
            split_frames.extend(out.frames)
        checks["split"] = compare_frames_by_identity(ref_frames, split_frames)

        all_passed = all(c["invariant_passed"] for c in checks.values())
        worst_weight = max(c["max_bucket_weight_diff"] for c in checks.values())
        worst_scalar = max(c["max_scalar_diff"] for c in checks.values())
        return {
            "batch_id": batch_id,
            "frame_count": len(ref_frames),
            "all_invariant": all_passed,
            "worst_bucket_weight_diff": worst_weight,
            "worst_scalar_diff": worst_scalar,
            "checks": checks,
        }

    def list_lineage(self, batch_id: str | None = None, limit: int = 100) -> list[LineageAuditEntry]:
        """Retrieve committed lineage audit records from LeaseWalVault."""
        return decode_lineage_rows(self.vault.fetch_lineage(batch_id=batch_id, limit=limit))
