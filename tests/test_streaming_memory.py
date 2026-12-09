"""Tests for bounded streaming memory and batched WAL transaction semantics."""

from __future__ import annotations

import json
import tempfile
import tracemalloc
import unittest
from pathlib import Path

from leasing_rec_feats.cli import load_policy, load_sample_json
from leasing_rec_feats.lease_lineage_store import LeaseLineageStoreService
from leasing_rec_feats.lease_lineage_store.benchmarking import synth_frames
from leasing_rec_feats.lease_lineage_store.framing_planner import FramingPolicy


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


class TestStreamingMemoryAndBulkWAL(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.policy = json.loads((_project_root() / "configs" / "leasing_policy.json").read_text())
        self.rollout = json.loads((_project_root() / "sample_data" / "schema_rollout.json").read_text())
        self.template = load_sample_json("telemetry_stream.json")["frames"]
        self.cutoff = "2026-12-05T08:00:00Z"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _engine(self, name: str) -> LeaseLineageStoreService:
        engine = LeaseLineageStoreService(Path(self._tmp.name) / name, self.policy)
        engine.bootstrap_schemas(self.rollout["schemas"])
        return engine

    def test_streaming_peak_memory_bounded_by_sub_batch_not_stream(self) -> None:
        small_engine = self._engine("small.db")
        large_engine = self._engine("large.db")
        policy = FramingPolicy(max_frames=128, max_bytes=4_000_000, max_head_wait_ms=10_000)

        def peak(engine: LeaseLineageStoreService, n: int) -> float:
            frames = synth_frames(self.template, n)
            tracemalloc.start()
            for sub in engine.iter_feature_sub_batches(
                batch_id=f"mem-{n}", raw_frames=frames, cutoff_ts_utc=self.cutoff,
                framing_policy=policy, persist_lineage=True,
            ):
                self.assertLessEqual(len(sub["frames"]), 128)
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return peak_bytes / (1024 * 1024)

        # An 8x larger stream must not require proportionally more peak memory.
        peak_small = peak(small_engine, 512)
        peak_large = peak(large_engine, 4096)
        self.assertLess(peak_large, peak_small * 2.0, msg=f"{peak_small=} {peak_large=}")

    def test_bulk_lineage_commit_is_atomic_and_ordered(self) -> None:
        engine = self._engine("bulk.db")
        frames = synth_frames(self.template, 300)
        res = engine.build_feature_frames(batch_id="bulk", raw_frames=frames, cutoff_ts_utc=self.cutoff)
        self.assertEqual(len(res.wal_sequences), 300)
        self.assertEqual(tuple(sorted(res.wal_sequences)), tuple(res.wal_sequences))
        lineage = engine.list_lineage(batch_id="bulk", limit=1000)
        self.assertEqual(len(lineage), 300)
        # WAL sequences are unique and monotonically increasing across sub-batch commits.
        seqs = [e.wal_seq for e in lineage]
        self.assertEqual(len(seqs), len(set(seqs)))

    def test_bulk_cache_writes_round_trip(self) -> None:
        engine = self._engine("cache.db")
        frames = synth_frames(self.template, 64)
        first = engine.build_feature_frames(
            batch_id="c1", raw_frames=frames, cutoff_ts_utc=self.cutoff, persist_lineage=False
        )
        self.assertEqual(first.cache_misses, 64)
        second = engine.build_feature_frames(
            batch_id="c2", raw_frames=frames, cutoff_ts_utc=self.cutoff, persist_lineage=False
        )
        self.assertEqual(second.cache_hits, 64)
        self.assertEqual(second.cache_misses, 0)


if __name__ == "__main__":
    unittest.main()
