"""Streaming path benchmark: peak memory should be flat in total stream length."""
from __future__ import annotations
import json, sys, tempfile, time, tracemalloc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from leasing_rec_feats.cli import load_policy, load_sample_json
from leasing_rec_feats.lease_lineage_store import LeaseLineageStoreService
from bench_baseline import synth_frames


def run_stream(n: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        eng = LeaseLineageStoreService(Path(tmp) / "st.db", load_policy())
        eng.bootstrap_schemas(load_sample_json("schema_rollout.json")["schemas"])
        frames = synth_frames(n)
        tracemalloc.start()
        t0 = time.perf_counter()
        total = 0
        sub_count = 0
        for sub in eng.iter_feature_sub_batches(
            batch_id="st", raw_frames=frames, cutoff_ts_utc="2026-12-05T08:00:00Z", persist_lineage=True
        ):
            total += len(sub["frames"])
            sub_count += 1
        el = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return {"frames": n, "elapsed_s": round(el, 4), "per_frame_ms": round(el / n * 1000, 4),
                "peak_mb": round(peak / 1048576, 3), "sub_batches": sub_count, "emitted": total}


if __name__ == "__main__":
    for n in (256, 1000, 2000, 4000, 8000):
        print(json.dumps(run_stream(n)))
