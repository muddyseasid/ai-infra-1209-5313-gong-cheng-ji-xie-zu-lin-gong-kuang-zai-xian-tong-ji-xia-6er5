"""Regression tests for batch=1 invariance, streaming memory, and lineage version pinning."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from leasing_rec_feats.cli import load_policy, load_sample_json
from leasing_rec_feats.lease_lineage_store import LeaseLineageStoreService
from leasing_rec_feats.lease_lineage_store.framing_planner import FramingPolicy


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


class TestBatchInvarianceHardening(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.policy = json.loads((_project_root() / "configs" / "leasing_policy.json").read_text())
        self.rollout = json.loads((_project_root() / "sample_data" / "schema_rollout.json").read_text())
        self.stream = json.loads((_project_root() / "sample_data" / "telemetry_stream.json").read_text())
        self.degraded = json.loads((_project_root() / "sample_data" / "degraded_telemetry.json").read_text())
        self.svc = LeaseLineageStoreService(Path(self._tmp.name) / "hard.db", self.policy)
        self.svc.bootstrap_schemas(self.rollout["schemas"])

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _new_engine(self, name: str) -> LeaseLineageStoreService:
        engine = LeaseLineageStoreService(Path(self._tmp.name) / name, self.policy)
        engine.bootstrap_schemas(self.rollout["schemas"])
        return engine

    def test_batch_composition_does_not_change_a_frame(self) -> None:
        """The original defect: a frame must match whether run alone or alongside train frames."""
        probe = dict(self.stream["frames"][0])
        probe["frame_id"] = "RIG-PROBE-F"
        probe["rig_id"] = "RIG-PROBE"
        probe["event_ts"] = "2026-12-05T09:00:00Z"
        probe["split_tag"] = "eval"

        tpl = dict(self.stream["frames"][0])
        train = []
        for i in range(30):
            f = dict(tpl)
            f["frame_id"] = f"TR-{i}"
            f["rig_id"] = f"TR-RIG-{i}"
            f["utilization_ratio"] = "0.95"
            f["event_ts"] = "2026-12-05T07:00:00Z"
            f["split_tag"] = "train"
            train.append(f)

        alone = self._new_engine("alone.db").build_feature_frames(
            batch_id="a", raw_frames=[probe], cutoff_ts_utc=self.stream["cutoff_ts"], persist_lineage=False
        )
        mixed = self._new_engine("mixed.db").build_feature_frames(
            batch_id="b", raw_frames=train + [probe],
            cutoff_ts_utc=self.stream["cutoff_ts"], persist_lineage=False,
        )
        fa = next(f for f in alone.frames if f["frame_id"] == "RIG-PROBE-F")
        fb = next(f for f in mixed.frames if f["frame_id"] == "RIG-PROBE-F")
        self.assertEqual(fa["utilization_final"], fb["utilization_final"])
        self.assertEqual(fa["reason_codes"], fb["reason_codes"])
        self.assertEqual(fa["fallback_tier"], fb["fallback_tier"])

    def test_reorder_and_split_invariance_on_mixed_stream(self) -> None:
        frames = self.stream["frames"] + self.degraded["frames"]
        report = self.svc.verify_reorder_and_split_invariance(
            batch_id="hard-inv",
            raw_frames=frames,
            cutoff_ts_utc=self.stream["cutoff_ts"],
            permutations=[list(reversed(range(len(frames)))), [3, 0, 6, 1, 5, 2, 4][: len(frames)]],
            split_sizes=[1, 2, 3],
        )
        self.assertTrue(report["all_invariant"], msg=json.dumps(report, default=str))
        self.assertLess(report["worst_bucket_weight_diff"], 1e-6)
        self.assertLess(report["worst_scalar_diff"], 1e-6)

    def test_streaming_and_aggregated_paths_agree(self) -> None:
        frames = self.stream["frames"] + self.degraded["frames"]
        aggregated = self.svc.build_feature_frames(
            batch_id="agg", raw_frames=frames, cutoff_ts_utc=self.stream["cutoff_ts"], persist_lineage=False
        )
        streamed: list[dict] = []
        for sub in self.svc.iter_feature_sub_batches(
            batch_id="strm", raw_frames=frames, cutoff_ts_utc=self.stream["cutoff_ts"], persist_lineage=False
        ):
            streamed.extend(sub["frames"])
        by_id_agg = {f["frame_id"]: f for f in aggregated.frames}
        self.assertEqual(set(by_id_agg), {f["frame_id"] for f in streamed})
        for f in streamed:
            ref = by_id_agg[f["frame_id"]]
            self.assertEqual(f["utilization_final"], ref["utilization_final"])
            self.assertEqual(f["reason_codes"], ref["reason_codes"])

    def test_lineage_pins_resolved_contract_version(self) -> None:
        res = self.svc.build_feature_frames(
            batch_id="pin", raw_frames=self.stream["frames"], cutoff_ts_utc=self.stream["cutoff_ts"]
        )
        self.assertEqual(len(res.resolved_versions), 1)
        pinned = res.resolved_versions[0]
        self.assertEqual(pinned["schema_id"], "rig-feat-v1")
        self.assertIn("lock_version", pinned)
        self.assertTrue(pinned["effective_from"])
        lineage = self.svc.list_lineage(batch_id="pin")
        self.assertTrue(all(entry.schema_lock_version >= 1 for entry in lineage))
        self.assertTrue(all(entry.effective_to for entry in lineage))
        self.assertEqual({entry.schema_id for entry in lineage}, {"rig-feat-v1"})

    def test_sub_batch_plan_reports_system_splits(self) -> None:
        frames = self.stream["frames"] * 20
        policy = FramingPolicy(max_frames=10, max_bytes=10_000_000, max_head_wait_ms=10_000)
        res = self.svc.build_feature_frames(
            batch_id="plan", raw_frames=frames, cutoff_ts_utc=self.stream["cutoff_ts"],
            persist_lineage=False, framing_policy=policy,
        )
        self.assertEqual(res.sub_batch_count, 8)
        self.assertEqual(sum(p["frame_count"] for p in res.sub_batch_plan), len(frames))
        self.assertTrue(any(p["split_reasons"] for p in res.sub_batch_plan))

    def test_empty_batch_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.build_feature_frames(batch_id="empty", raw_frames=[], cutoff_ts_utc=self.stream["cutoff_ts"])


if __name__ == "__main__":
    unittest.main()
