"""Deterministic fault replay: degraded/OOD frames must yield stable, auditable outcomes.

Replays a recorded telemetry capture twice and asserts that every frame — including malformed,
out-of-range, null-sentinel, and OOD cases — produces identical feature vectors, reason codes,
fallback tiers, and pinned schema versions across runs and against batch=1. This guards the
degraded-path reason-code table against regressions and proves recovery is reproducible.
"""

from __future__ import annotations

from typing import Any

from leasing_rec_feats.lease_lineage_store import LeaseLineageStoreService

from .lineage_ledger import compare_frames_by_identity


def replay_fault_capture(
    engine: LeaseLineageStoreService,
    *,
    batch_id: str,
    frames: list[dict[str, Any]],
    cutoff_ts_utc: str,
) -> dict[str, Any]:
    """Replay a fault capture twice (mixed then batch=1) and verify deterministic recovery."""
    first = engine.build_feature_frames(
        batch_id=f"{batch_id}-run-1",
        raw_frames=frames,
        cutoff_ts_utc=cutoff_ts_utc,
        persist_lineage=True,
    )
    second = engine.build_feature_frames(
        batch_id=f"{batch_id}-run-2",
        raw_frames=frames,
        cutoff_ts_utc=cutoff_ts_utc,
        persist_lineage=False,
    )
    replay_diff = compare_frames_by_identity(list(first.frames), list(second.frames))

    strict = engine.verify_reorder_and_split_invariance(
        batch_id=f"{batch_id}-strict",
        raw_frames=frames,
        cutoff_ts_utc=cutoff_ts_utc,
    )

    reason_code_counts: dict[str, int] = {}
    fallback_frames = 0
    for frame in first.frames:
        if frame["fallback_used"]:
            fallback_frames += 1
        for code in frame["reason_codes"]:
            reason_code_counts[code] = reason_code_counts.get(code, 0) + 1

    lineage = engine.list_lineage(batch_id=f"{batch_id}-run-1", limit=len(frames))
    pinned = [
        {
            "frame_id": entry.frame_id,
            "schema_id": entry.schema_id,
            "schema_lock_version": entry.schema_lock_version,
            "effective_from": entry.effective_from,
            "effective_to": entry.effective_to,
        }
        for entry in lineage
    ]

    return {
        "mode": "fault-replay",
        "batch_id": batch_id,
        "frame_count": len(frames),
        "fallback_frames": fallback_frames,
        "reason_code_counts": dict(sorted(reason_code_counts.items())),
        "replay_deterministic": replay_diff["invariant_passed"],
        "reorder_split_invariant": strict["all_invariant"],
        "worst_scalar_diff": max(
            replay_diff["max_scalar_diff"], strict["worst_scalar_diff"]
        ),
        "lineage_pinned_versions": pinned,
    }
