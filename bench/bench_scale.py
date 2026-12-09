"""Scaling benchmark: peak memory must stay bounded and tail latency drop vs legacy."""
from __future__ import annotations

import json
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from leasing_rec_feats.cli import load_policy, load_sample_json  # noqa: E402
from leasing_rec_feats.lease_lineage_store import LeaseLineageStoreService  # noqa: E402
from bench_baseline import synth_frames  # noqa: E402


def run(n: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        engine = LeaseLineageStoreService(Path(tmp) / "s.db", load_policy())
        engine.bootstrap_schemas(load_sample_json("schema_rollout.json")["schemas"])
        frames = synth_frames(n)
        tracemalloc.start()
        t0 = time.perf_counter()
        res = engine.build_feature_frames(batch_id="s", raw_frames=frames, cutoff_ts_utc="2026-12-05T08:00:00Z")
        elapsed = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return {
            "frames": n,
            "elapsed_s": round(elapsed, 4),
            "per_frame_ms": round(elapsed / n * 1000, 4),
            "peak_mb": round(peak / (1024 * 1024), 3),
            "sub_batches": res.sub_batch_count,
        }


if __name__ == "__main__":
    for n in (256, 1000, 2000, 4000):
        print(json.dumps(run(n)))
