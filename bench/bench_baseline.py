"""Baseline benchmark: timing + peak memory for online batch framing."""
from __future__ import annotations

import json
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leasing_rec_feats.cli import load_policy, load_sample_json  # noqa: E402
from leasing_rec_feats.lease_lineage_store import LeaseLineageStoreService  # noqa: E402


def synth_frames(n: int) -> list[dict]:
    base = load_sample_json("telemetry_stream.json")["frames"]
    out = []
    for i in range(n):
        f = dict(base[i % len(base)])
        f["frame_id"] = f"FRM-BENCH-{i:06d}"
        f["rig_id"] = f"RIG-BENCH-{i % 50:03d}"
        out.append(f)
    return out


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    with tempfile.TemporaryDirectory() as tmp:
        engine = LeaseLineageStoreService(Path(tmp) / "bench.db", load_policy())
        engine.bootstrap_schemas(load_sample_json("schema_rollout.json")["schemas"])
        frames = synth_frames(n)
        cutoff = "2026-12-05T08:00:00Z"

        tracemalloc.start()
        t0 = time.perf_counter()
        res = engine.build_feature_frames(batch_id="bench", raw_frames=frames, cutoff_ts_utc=cutoff)
        elapsed = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(json.dumps({
            "frames": n,
            "elapsed_s": round(elapsed, 4),
            "per_frame_ms": round(elapsed / n * 1000, 4),
            "peak_mb": round(peak / (1024 * 1024), 3),
            "cache_misses": res.cache_misses,
            "fallback_count": res.fallback_count,
        }, indent=2))


if __name__ == "__main__":
    main()
