"""Tests for fixed-memory streaming drift accumulation matching batch evaluation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from leasing_rec_feats.cli import load_policy, load_sample_json
from leasing_rec_feats.bucket_compat_shim import BucketCompatShimService
from leasing_rec_feats.fleet_wire_decoder import FleetWireDecoderService
from leasing_rec_feats.lease_lineage_store import LeaseLineageStoreService
from leasing_rec_feats.telemetry_drift_gate import TelemetryDriftGateService
from leasing_rec_feats.telemetry_drift_gate.drift_monitor import StreamingDriftAccumulator


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


class TestStreamingDriftAccumulator(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.policy = json.loads((_project_root() / "configs" / "leasing_policy.json").read_text())
        self.rollout = json.loads((_project_root() / "sample_data" / "schema_rollout.json").read_text())
        self.stream = json.loads((_project_root() / "sample_data" / "telemetry_stream.json").read_text())
        svc = LeaseLineageStoreService(Path(self._tmp.name) / "drift.db", self.policy)
        svc.bootstrap_schemas(self.rollout["schemas"])
        self.schema = svc.schemas.get_schema("rig-feat-v1")
        self.decoder = FleetWireDecoderService()
        self.compat = BucketCompatShimService()
        self.gate = TelemetryDriftGateService()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_streaming_matches_batch_drift_and_is_order_invariant(self) -> None:
        decoded = self.decoder.decode_batch("d", self.stream["frames"])
        aligned = [self.compat.align_frame(f, self.schema) for f in decoded.frames]

        # Reference: existing per-feature batch evaluator.
        ref = {
            feat: self.gate.evaluate_feature_drift(feat, aligned, self.schema)
            for feat in sorted(self.schema.bins)
        }

        # Streaming accumulation in original order.
        acc = StreamingDriftAccumulator(self.schema)
        for item in aligned:
            acc.add(item)
        snap = acc.snapshot(
            psi_warn=self.gate.psi_warn,
            psi_breach=self.gate.psi_breach,
            ks_breach=self.gate.ks_breach,
        )

        # Streaming accumulation in shuffled order must yield identical histograms.
        acc_shuf = StreamingDriftAccumulator(self.schema)
        for item in reversed(aligned):
            acc_shuf.add(item)
        snap_shuf = acc_shuf.snapshot(
            psi_warn=self.gate.psi_warn,
            psi_breach=self.gate.psi_breach,
            ks_breach=self.gate.ks_breach,
        )

        for feat in sorted(self.schema.bins):
            self.assertEqual(snap[feat].psi, ref[feat].psi)
            self.assertEqual(snap[feat].ks_stat, ref[feat].ks_stat)
            self.assertEqual(snap[feat].drift_status, ref[feat].drift_status)
            self.assertEqual(snap[feat].sample_count, ref[feat].sample_count)
            self.assertEqual(snap_shuf[feat].psi, snap[feat].psi)
            self.assertEqual(snap_shuf[feat].ks_stat, snap[feat].ks_stat)


if __name__ == "__main__":
    unittest.main()
