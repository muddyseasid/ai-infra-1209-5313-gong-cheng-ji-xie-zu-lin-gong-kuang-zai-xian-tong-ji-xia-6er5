"""Concurrency tests for thread-local pooled SQLite connections and the write lock."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

from leasing_rec_feats.cli import load_policy, load_sample_json
from leasing_rec_feats.lease_lineage_store import LeaseLineageStoreService
from leasing_rec_feats.lease_lineage_store.benchmarking import synth_frames


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


class TestVaultConcurrency(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.policy = json.loads((_project_root() / "configs" / "leasing_policy.json").read_text())
        self.rollout = json.loads((_project_root() / "sample_data" / "schema_rollout.json").read_text())
        self.template = load_sample_json("telemetry_stream.json")["frames"]
        self.cutoff = "2026-12-05T08:00:00Z"
        self.engine = LeaseLineageStoreService(Path(self._tmp.name) / "conc.db", self.policy)
        self.engine.bootstrap_schemas(self.rollout["schemas"])

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_parallel_batches_commit_all_lineage_without_corruption(self) -> None:
        threads = 6
        per_thread = 40
        errors: list[BaseException] = []
        barrier = threading.Barrier(threads)

        def worker(t: int) -> None:
            try:
                frames = synth_frames(self.template, per_thread)
                for f in frames:
                    f["frame_id"] = f"T{t}-" + f["frame_id"]
                barrier.wait()
                res = self.engine.build_feature_frames(
                    batch_id=f"conc-{t}", raw_frames=frames, cutoff_ts_utc=self.cutoff
                )
                self.assertEqual(len(res.wal_sequences), per_thread)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        runners = [threading.Thread(target=worker, args=(t,)) for t in range(threads)]
        for r in runners:
            r.start()
        for r in runners:
            r.join(timeout=30)

        self.assertEqual(errors, [])
        total = threads * per_thread
        lineage = self.engine.list_lineage(limit=total + 10)
        self.assertEqual(len(lineage), total)
        seqs = [e.wal_seq for e in lineage]
        self.assertEqual(len(seqs), len(set(seqs)), "duplicate WAL sequences indicate a race")

    def test_promotion_under_concurrent_reads_keeps_single_active(self) -> None:
        stop = threading.Event()
        errors: list[BaseException] = []

        def reader() -> None:
            i = 0
            try:
                while not stop.is_set():
                    frames = synth_frames(self.template, 8)
                    self.engine.build_feature_frames(
                        batch_id=f"r-{threading.get_ident()}-{i}",
                        raw_frames=frames,
                        cutoff_ts_utc=self.cutoff,
                        persist_lineage=False,
                    )
                    i += 1
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        readers = [threading.Thread(target=reader) for _ in range(4)]
        for r in readers:
            r.start()

        v2 = self.engine.schemas.get_schema("rig-feat-v2")
        self.engine.upgrade_schema_and_propagate(
            schema_id="rig-feat-v2",
            expected_lock_version=v2.lock_version,
            cutoff_ts_utc=self.cutoff,
        )
        stop.set()
        for r in readers:
            r.join(timeout=30)
        self.assertEqual(errors, [])
        active = [s for s in self.engine.schemas.list_schemas() if s.status == "ACTIVE"]
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0].schema_id, "rig-feat-v2")


if __name__ == "__main__":
    unittest.main()
