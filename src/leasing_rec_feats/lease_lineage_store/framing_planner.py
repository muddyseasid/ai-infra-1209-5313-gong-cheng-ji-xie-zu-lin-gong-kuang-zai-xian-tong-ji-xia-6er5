"""Pure online framing planner: the system (not callers) decides when to split batches.

The planner is intentionally independent of feature semantics. It only sees arrival order,
per-device age and an estimated wire size, so reordering or splitting the incoming stream can
never change a frame's computed features — it only changes which sub-batch a frame is emitted
in. Keeping this module free of service/WAL dependencies makes the split policy unit-testable
and guarantees it cannot introduce batch coupling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass(frozen=True)
class FramingPolicy:
    """Knobs controlling when the planner closes a sub-batch.

    max_frames: hard cap on frames in one sub-batch.
    max_bytes: soft cap on cumulative estimated wire size (drives peak memory).
    max_head_wait_ms: once the oldest waiting device reaches this age, flush (tail latency).
    target_bytes: flush hint threshold; crossing it makes the planner prefer an early split.
    """

    max_frames: int = 256
    max_bytes: int = 4 * 1024 * 1024
    max_head_wait_ms: int = 120
    target_bytes: int = 2 * 1024 * 1024

    def __post_init__(self) -> None:
        if self.max_frames < 1:
            raise ValueError("FRAMING_POLICY_INVALID: max_frames must be >= 1")
        if self.max_bytes < 1:
            raise ValueError("FRAMING_POLICY_INVALID: max_bytes must be >= 1")
        if self.max_head_wait_ms < 1:
            raise ValueError("FRAMING_POLICY_INVALID: max_head_wait_ms must be >= 1")
        if self.target_bytes < 1:
            raise ValueError("FRAMING_POLICY_INVALID: target_bytes must be >= 1")
        # Adapt an oversized soft target down to the hard cap so small max_bytes stays valid.
        if self.target_bytes > self.max_bytes:
            object.__setattr__(self, "target_bytes", self.max_bytes)


@dataclass(frozen=True)
class PlannedSubBatch:
    """One system-decided slice of the input stream, preserving original frame order."""

    index: int
    frame_positions: tuple[int, ...]
    estimated_bytes: int
    max_head_wait_ms: int
    split_reasons: tuple[str, ...] = field(default_factory=tuple)


def estimate_frame_bytes(frame: dict[str, Any]) -> int:
    """Estimate retained wire size of one raw frame without retaining extra buffers."""
    # JSON length is a stable, dependency-free proxy for decoded/aligned retention cost.
    return len(repr(frame).encode("utf-8", errors="ignore"))


def plan_sub_batches(
    frames: Sequence[dict[str, Any]],
    policy: FramingPolicy,
    *,
    arrival_age_ms: Sequence[int] | None = None,
) -> list[PlannedSubBatch]:
    """Split ``frames`` into sub-batches using only size/count/wait budgets.

    A split is forced when adding the next frame would exceed max_frames or max_bytes, or
    when the oldest waiting device has reached max_head_wait_ms. The split never inspects
    feature values, so any permutation or partition still yields per-frame outputs identical
    to batch=1 processing.
    """
    if not frames:
        return []
    if arrival_age_ms is not None and len(arrival_age_ms) != len(frames):
        raise ValueError("FRAMING_AGE_MISMATCH: arrival_age_ms length must equal frames length")

    plans: list[PlannedSubBatch] = []
    positions: list[int] = []
    byte_sum = 0
    head_wait = 0
    split_reasons: set[str] = set()

    def flush() -> None:
        nonlocal positions, byte_sum, head_wait, split_reasons
        if positions:
            plans.append(
                PlannedSubBatch(
                    index=len(plans),
                    frame_positions=tuple(positions),
                    estimated_bytes=byte_sum,
                    max_head_wait_ms=head_wait,
                    split_reasons=tuple(sorted(split_reasons)),
                )
            )
        positions = []
        byte_sum = 0
        head_wait = 0
        split_reasons = set()

    for pos, frame in enumerate(frames):
        size = estimate_frame_bytes(frame)
        age = int(arrival_age_ms[pos]) if arrival_age_ms is not None else 0
        head_wait = max(head_wait, age)

        if positions:
            if len(positions) >= policy.max_frames:
                split_reasons.add("MAX_FRAMES")
                flush()
            elif byte_sum + size > policy.max_bytes:
                split_reasons.add("MAX_BYTES")
                flush()
            elif head_wait >= policy.max_head_wait_ms:
                split_reasons.add("HEAD_WAIT_BUDGET")
                flush()

        positions.append(pos)
        byte_sum += size
        head_wait = max(head_wait, age)

    flush()
    return plans
