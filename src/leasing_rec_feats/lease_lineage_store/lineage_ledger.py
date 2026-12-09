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
    )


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
