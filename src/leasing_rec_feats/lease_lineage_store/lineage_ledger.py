"""Lineage ledger persistence helpers, cross-version replay diffing, and batch invariance math."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from leasing_rec_feats.core import LeaseWalVault
from leasing_rec_feats.digest_feat_cache.contracts import RecommendedFeatureFrame

from .contracts import BatchInvarianceReport, LineageAuditEntry


def make_lineage_id(batch_id: str, frame_id: str, config_digest: str) -> str:
    """Create deterministic lineage identifier."""
    digest = hashlib.sha256(f"{batch_id}|{frame_id}|{config_digest}".encode("utf-8")).hexdigest()[:16]
    return f"LIN-{digest}"


def record_lineage_frame(
    vault: LeaseWalVault,
    batch_id: str,
    frame: RecommendedFeatureFrame,
    *,
    schema_lock_version: int = 1,
    effective_from: str = "",
    effective_to: str = "",
) -> LineageAuditEntry:
    """Persist a RecommendedFeatureFrame into LeaseWalVault lineage ledger."""
    lineage_id = make_lineage_id(batch_id, frame.frame_id, frame.config_digest)
    vector = frame.to_dict()
    wal_seq = vault.append_lineage(
        lineage_id=lineage_id,
        batch_id=batch_id,
        frame_id=frame.frame_id,
        schema_id=frame.schema_id,
        config_digest=frame.config_digest,
        fallback_used=frame.fallback_used,
        reason_codes=list(frame.reason_codes),
        vector=vector,
        schema_lock_version=schema_lock_version,
        effective_from=effective_from,
        effective_to=effective_to,
    )
    return LineageAuditEntry(
        lineage_id=lineage_id,
        batch_id=batch_id,
        frame_id=frame.frame_id,
        schema_id=frame.schema_id,
        config_digest=frame.config_digest,
        fallback_used=frame.fallback_used,
        reason_codes=frame.reason_codes,
        wal_seq=wal_seq,
        vector=vector,
        schema_lock_version=schema_lock_version,
        effective_from=effective_from,
        effective_to=effective_to,
    )


def build_lineage_records(
    batch_id: str,
    frames: Sequence[tuple[RecommendedFeatureFrame, int, str, str]],
) -> list[dict[str, Any]]:
    """Assemble bulk lineage payloads without writing, pinning each frame's effective contract."""
    records: list[dict[str, Any]] = []
    for frame, lock_version, eff_from, eff_to in frames:
        lineage_id = make_lineage_id(batch_id, frame.frame_id, frame.config_digest)
        records.append(
            {
                "lineage_id": lineage_id,
                "batch_id": batch_id,
                "frame_id": frame.frame_id,
                "schema_id": frame.schema_id,
                "config_digest": frame.config_digest,
                "fallback_used": frame.fallback_used,
                "reason_codes": list(frame.reason_codes),
                "vector": frame.to_dict(),
                "schema_lock_version": lock_version,
                "effective_from": eff_from,
                "effective_to": eff_to,
            }
        )
    return records


def decode_lineage_rows(rows: Sequence[dict[str, Any]]) -> list[LineageAuditEntry]:
    """Convert raw SQLite lineage rows into structured LineageAuditEntry objects."""
    entries: list[LineageAuditEntry] = []
    for row in rows:
        entries.append(
            LineageAuditEntry(
                lineage_id=str(row["lineage_id"]),
                batch_id=str(row["batch_id"]),
                frame_id=str(row["frame_id"]),
                schema_id=str(row["schema_id"]),
                config_digest=str(row["config_digest"]),
                fallback_used=bool(row["fallback_used"]),
                reason_codes=tuple(json.loads(str(row["reason_codes_json"]))),
                wal_seq=int(row["wal_seq"]),
                vector=json.loads(str(row["vector_json"])),
                schema_lock_version=int(dict(row).get("schema_lock_version", 1) or 1),
                effective_from=str(dict(row).get("effective_from", "") or ""),
                effective_to=str(dict(row).get("effective_to", "") or ""),
            )
        )
    return entries


def compare_single_vs_batch_frames(
    batch_id: str,
    single_frames: Sequence[dict[str, Any]],
    mixed_frames: Sequence[dict[str, Any]],
    *,
    tolerance: float = 1e-6,
) -> BatchInvarianceReport:
    """Compare batch=1 outputs against mixed-batch outputs element-by-element."""
    if len(single_frames) != len(mixed_frames):
        raise ValueError("INVARIANCE_COUNT_MISMATCH")

    max_w_diff = 0.0
    max_s_diff = 0.0
    reason_mismatches = 0

    for sf, mf in zip(single_frames, mixed_frames):
        for feat, sw_list in sf["bucket_weights"].items():
            mw_list = mf["bucket_weights"].get(feat, ())
            if len(sw_list) != len(mw_list):
                max_w_diff = max(max_w_diff, 1.0)
                continue
            for a, b in zip(sw_list, mw_list):
                max_w_diff = max(max_w_diff, abs(float(a) - float(b)))

        for key in ("utilization_final", "hydraulic_bar_final", "trust_confidence"):
            max_s_diff = max(max_s_diff, abs(float(sf[key]) - float(mf[key])))

        if list(sf.get("reason_codes", ())) != list(mf.get("reason_codes", ())):
            reason_mismatches += 1

    passed = max_w_diff < tolerance and max_s_diff < tolerance and reason_mismatches == 0
    return BatchInvarianceReport(
        batch_id=batch_id,
        frame_count=len(single_frames),
        max_bucket_weight_diff=round(max_w_diff, 12),
        max_scalar_diff=round(max_s_diff, 12),
        reason_mismatch_count=reason_mismatches,
        invariant_passed=passed,
    )


_SCALAR_KEYS = (
    "utilization_final",
    "hydraulic_bar_final",
    "trust_confidence",
    "prior_rent_cny",
)
_DISCRETE_KEYS = ("schema_id", "fallback_used", "fallback_tier", "region", "rig_category", "tonnage_band")


def compare_frames_by_identity(
    reference: Sequence[dict[str, Any]],
    candidate: Sequence[dict[str, Any]],
    *,
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Order-independent comparison keyed by frame_id.

    Used to prove that arbitrary reordering or sub-batch splitting leaves every per-frame
    output identical to independent single-frame (batch=1) recomputation. Compares bucket
    weight vectors, scalar features, reason codes, and the resolved contract identity.
    """
    ref_by_id = {str(f["frame_id"]): f for f in reference}
    cand_by_id = {str(f["frame_id"]): f for f in candidate}
    missing = sorted(set(ref_by_id) - set(cand_by_id))
    extra = sorted(set(cand_by_id) - set(ref_by_id))
    if missing or extra or len(ref_by_id) != len(cand_by_id):
        raise ValueError(
            f"INVARIANCE_IDENTITY_MISMATCH: missing={missing} extra={extra}"
        )

    max_weight_diff = 0.0
    max_scalar_diff = 0.0
    reason_mismatches = 0
    discrete_mismatches = 0
    for frame_id, rf in ref_by_id.items():
        cf = cand_by_id[frame_id]
        for feat, weights in rf["bucket_weights"].items():
            other = cf["bucket_weights"].get(feat, ())
            if len(weights) != len(other):
                max_weight_diff = max(max_weight_diff, 1.0)
                continue
            for a, b in zip(weights, other):
                max_weight_diff = max(max_weight_diff, abs(float(a) - float(b)))
        for key in _SCALAR_KEYS:
            max_scalar_diff = max(max_scalar_diff, abs(float(rf[key]) - float(cf[key])))
        if list(rf.get("reason_codes", ())) != list(cf.get("reason_codes", ())):
            reason_mismatches += 1
        for key in _DISCRETE_KEYS:
            if rf.get(key) != cf.get(key):
                discrete_mismatches += 1

    passed = (
        max_weight_diff < tolerance
        and max_scalar_diff < tolerance
        and reason_mismatches == 0
        and discrete_mismatches == 0
    )
    return {
        "frame_count": len(ref_by_id),
        "max_bucket_weight_diff": round(max_weight_diff, 12),
        "max_scalar_diff": round(max_scalar_diff, 12),
        "reason_mismatch_count": reason_mismatches,
        "discrete_mismatch_count": discrete_mismatches,
        "invariant_passed": passed,
    }
