"""Unit tests for lease_lineage_store subpackage ( and )."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from leasing_rec_feats.lease_lineage_store import LeaseLineageStoreService


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


class TestLeaseLineageStore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.policy = json.loads((_project_root() / "configs" / "leasing_policy.json").read_text(encoding="utf-8"))
        self.rollout = json.loads((_project_root() / "sample_data" / "schema_rollout.json").read_text(encoding="utf-8"))
        self.stream = json.loads((_project_root() / "sample_data" / "telemetry_stream.json").read_text(encoding="utf-8"))
        self.degraded = json.loads(
            (_project_root() / "sample_data" / "degraded_telemetry.json").read_text(encoding="utf-8")
        )
        self.svc = LeaseLineageStoreService(Path(self._tmp.name) / "lineage.db", self.policy)
        self.svc.bootstrap_schemas(self.rollout["schemas"])

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_build_feature_frames_persists_wal_lineage(self) -> None:
        res = self.svc.build_feature_frames(
            batch_id=self.stream["batch_id"],
            raw_frames=self.stream["frames"],
            cutoff_ts_utc=self.stream["cutoff_ts"],
        )
        self.assertEqual(res.active_schema_id, "rig-feat-v1")
        self.assertEqual(len(res.frames), 4)
        self.assertEqual(len(res.wal_sequences), 4)
        rows = self.svc.list_lineage(batch_id=self.stream["batch_id"])
        self.assertEqual(len(rows), 4)

    def test_cache_hit_on_repeated_identical_batch(self) -> None:
        first = self.svc.build_feature_frames(
            batch_id="b-repeat",
            raw_frames=self.stream["frames"],
            cutoff_ts_utc=self.stream["cutoff_ts"],
        )
        second = self.svc.build_feature_frames(
            batch_id="b-repeat",
            raw_frames=self.stream["frames"],
            cutoff_ts_utc=self.stream["cutoff_ts"],
        )
        self.assertEqual(first.cache_misses, 4)
        self.assertEqual(second.cache_hits, 4)
        self.assertEqual(second.cache_misses, 0)

    def test_schema_upgrade_propagates_cache_invalidation_and_rebuild(self) -> None:
        """Promoting v2 invalidates v1 cached frames and triggers rebuild under v2."""
        self.svc.build_feature_frames(
            batch_id="b-pre",
            raw_frames=self.stream["frames"],
            cutoff_ts_utc=self.stream["cutoff_ts"],
        )
        v2 = self.svc.schemas.get_schema("rig-feat-v2")
        assert v2 is not None
        prop = self.svc.upgrade_schema_and_propagate(
            schema_id="rig-feat-v2",
            expected_lock_version=v2.lock_version,
            cutoff_ts_utc=self.stream["cutoff_ts"],
            training_payloads=self.stream["frames"],
        )
        self.assertEqual(prop["promotion"]["new_status"], "ACTIVE")
        self.assertGreaterEqual(prop["cache_invalidation"]["wal_evicted"], 1)

        rebuilt = self.svc.build_feature_frames(
            batch_id="b-post",
            raw_frames=self.stream["frames"],
            cutoff_ts_utc=self.stream["cutoff_ts"],
            source_schema_id="rig-feat-v1",
        )
        self.assertEqual(rebuilt.active_schema_id, "rig-feat-v2")
        self.assertEqual(rebuilt.cache_misses, 4)

    def test_batch_one_vs_mixed_batch_invariance_on_clean_and_degraded(self) -> None:
        """Mixed batch of clean + OOD + missing frames matches batch=1 frame outputs."""
        mixed_inputs = self.stream["frames"] + self.degraded["frames"]
        inv = self.svc.verify_batch_invariance(
            batch_id="inv-mixed",
            raw_frames=mixed_inputs,
            cutoff_ts_utc=self.stream["cutoff_ts"],
        )
        self.assertTrue(inv.invariant_passed)
        self.assertLess(inv.max_bucket_weight_diff, 1e-6)
        self.assertLess(inv.max_scalar_diff, 1e-6)
        self.assertEqual(inv.reason_mismatch_count, 0)

    def test_degraded_batch_triggers_prior_fallback_and_lineage_flags(self) -> None:
        res = self.svc.build_feature_frames(
            batch_id=self.degraded["batch_id"],
            raw_frames=self.degraded["frames"],
            cutoff_ts_utc=self.degraded["cutoff_ts"],
        )
        self.assertGreaterEqual(res.fallback_count, 2)
        lineage = self.svc.list_lineage(batch_id=self.degraded["batch_id"])
        self.assertTrue(any(item.fallback_used for item in lineage))

    def test_wal_events_record_schema_promotion_and_lineage_commits(self) -> None:
        self.svc.build_feature_frames(
            batch_id="b-wal",
            raw_frames=self.stream["frames"][:2],
            cutoff_ts_utc=self.stream["cutoff_ts"],
        )
        events = self.svc.vault.fetch_wal_events(limit=20)
        event_types = {e["event_type"] for e in events}
        self.assertIn("SCHEMA_UPSERT", event_types)
        self.assertIn("LINEAGE_COMMIT", event_types)


if __name__ == "__main__":
    unittest.main()
