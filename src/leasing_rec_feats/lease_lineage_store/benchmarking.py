"""Online framing benchmark: throughput, tail latency, and bounded peak-memory checks."""

from __future__ import annotations

import time
import tracemalloc
from typing import Any

from leasing_rec_feats.lease_lineage_store import LeaseLineageStoreService

from .framing_planner import FramingPolicy


def synth_frames(template: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """Expand a small template stream into n unique frames for load generation."""
    out: list[dict[str, Any]] = []
    for i in range(n):
        frame = dict(template[i % len(template)])
        frame["frame_id"] = f"FRM-BENCH-{i:06d}"
        frame["rig_id"] = f"RIG-BENCH-{i % 50:03d}"
        out.append(frame)
    return out


def run_benchmark(
    engine: LeaseLineageStoreService,
    *,
    template_frames: list[dict[str, Any]],
    sizes: list[int],
    cutoff_ts_utc: str,
) -> dict[str, Any]:
    """Measure streaming and aggregated framing latency plus flat peak-memory behavior."""
    observations = []
    for n in sizes:
        frames = synth_frames(template_frames, n)

        tracemalloc.start()
        stream_start = time.perf_counter()
        sub_start = stream_start
        sub_latencies: list[float] = []
        emitted = 0
        sub_batches = 0
        for sub in engine.iter_feature_sub_batches(
            batch_id=f"bench-stream-{n}",
            raw_frames=frames,
            cutoff_ts_utc=cutoff_ts_utc,
            persist_lineage=True,
        ):
            sub_end = time.perf_counter()
            sub_latencies.append(sub_end - sub_start)
            sub_start = sub_end
            emitted += len(sub["frames"])
            sub_batches += 1
        stream_elapsed = time.perf_counter() - stream_start
        _, stream_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        t_agg_start = time.perf_counter()
        agg = engine.build_feature_frames(
            batch_id=f"bench-agg-{n}",
            raw_frames=frames,
            cutoff_ts_utc=cutoff_ts_utc,
            persist_lineage=False,
        )
        agg_elapsed = time.perf_counter() - t_agg_start

        observations.append(
            {
                "frames": n,
                "emitted": emitted,
                "sub_batches": sub_batches,
                "stream_elapsed_s": round(stream_elapsed, 4),
                "stream_per_frame_ms": round(stream_elapsed / n * 1000, 4),
                "stream_peak_mb": round(stream_peak / (1024 * 1024), 3),
                "aggregated_elapsed_s": round(agg_elapsed, 4),
                "aggregated_per_frame_ms": round(agg_elapsed / n * 1000, 4),
                "max_sub_batch_tail_ms": round(max(sub_latencies) * 1000, 4),
                "cache_hits": agg.cache_hits,
                "cache_misses": agg.cache_misses,
            }
        )

    peaks = [o["stream_peak_mb"] for o in observations]
    return {
        "mode": "bench",
        "framing_policy": {
            "max_frames": engine.framing_policy.max_frames,
            "max_bytes": engine.framing_policy.max_bytes,
            "max_head_wait_ms": engine.framing_policy.max_head_wait_ms,
        },
        "observations": observations,
        "peak_memory_flat": (max(peaks) - min(peaks)) < 1.0 if len(peaks) > 1 else True,
        "min_stream_peak_mb": min(peaks),
        "max_stream_peak_mb": max(peaks),
    }
