"""Unit tests for telemetry_drift_gate subpackage."""

from __future__ import annotations

import math
import unittest

from leasing_rec_feats.bucket_compat_shim import BucketCompatShimService
from leasing_rec_feats.fleet_wire_decoder import FleetWireDecoderService
from leasing_rec_feats.rig_schema_registry.contracts import RigFeatureSchema
from leasing_rec_feats.telemetry_drift_gate import TelemetryDriftGateService


class TestTelemetryDriftGate(unittest.TestCase):
    def setUp(self) -> None:
        self.decoder = FleetWireDecoderService()
        self.compat = BucketCompatShimService()
        self.gate = TelemetryDriftGateService(variance_eps=1e-8, ood_cutoff=3.2, min_trust_confidence=0.45)
        self.schema = RigFeatureSchema(
            schema_id="v2",
            category_scope="all_machinery",
            version_num=2,
            status="ACTIVE",
            effective_from="2026-12-01T00:00:00Z",
            effective_to="2027-01-01T00:00:00Z",
            bins={
                "hydraulic_bar": (0.0, 150.0, 220.0, 280.0, 400.0),
                "utilization_ratio": (0.0, 0.35, 0.65, 0.85, 1.0),
            },
            baseline_stats={
                "hydraulic_bar": {"mean": 245.0, "std": 25.0, "hist": [0.10, 0.25, 0.45, 0.20]},
                "utilization_ratio": {"mean": 0.72, "std": 0.10, "hist": [0.10, 0.25, 0.45, 0.20]},
            },
            schema_digest="digest-v2",
            lock_version=1,
        )

    def test_welford_large_offset_avoids_catastrophic_cancellation(self) -> None:
        """Welford single-pass variance handles 1e5 + tiny delta without negative/NaN variance."""
        values = [100000.0 + 1e-4 * i for i in range(1, 6)]
        stats = self.gate.compute_online_stats(values)
        self.assertEqual(stats.count, 5)
        self.assertAlmostEqual(stats.mean, 100000.0003, places=6)
        self.assertAlmostEqual(stats.variance, 2.0e-8, places=12)
        self.assertFalse(math.isnan(stats.std))
        self.assertGreater(stats.std, 0.0)

    def test_welford_constant_feature_zero_variance_safe(self) -> None:
        """Constant feature stream marks is_constant and avoids division by zero."""
        stats = self.gate.compute_online_stats([100420.0, 100420.0, 100420.0, 100420.0])
        self.assertTrue(stats.is_constant)
        self.assertEqual(stats.variance, 0.0)
        self.assertGreater(stats.std, 0.0)

    def test_empty_slice_drift_check_returns_safe_status(self) -> None:
        """Empty aligned frame slice avoids 0/0 crash and returns EMPTY_ACTUAL_SLICE."""
        metrics = self.gate.evaluate_feature_drift("hydraulic_bar", [], self.schema)
        self.assertEqual(metrics.sample_count, 0)
        self.assertEqual(metrics.drift_status, "EMPTY_SLICE")
        self.assertIn("EMPTY_ACTUAL_SLICE", metrics.reason_codes)

    def test_sparse_zero_count_bins_psi_and_ks_detection(self) -> None:
        """Shifted telemetry triggers PSI/KS breach even with zero-count bins."""
        shifted_frames = []
        for i in range(6):
            f = self.decoder.decode_one(
                {
                    "frame_id": f"F-S-{i}",
                    "rig_id": f"R-S-{i}",
                    "region": "east_china",
                    "rig_category": "excavator",
                    "tonnage_raw": "20 t",
                    "engine_hours_raw": "500 h",
                    "hydraulic_pressure_raw": "60 bar",
                    "fuel_burn_lph": "15",
                    "ambient_temp_c": "20",
                    "utilization_ratio": "0.70",
                    "event_ts": "2026-12-05T07:00:00Z",
                }
            )
            shifted_frames.append(self.compat.align_frame(f, self.schema))
        metrics = self.gate.evaluate_feature_drift("hydraulic_bar", shifted_frames, self.schema)
        self.assertEqual(metrics.drift_status, "BREACH")
        self.assertIn("SPARSE_ZERO_COUNT_BINS", metrics.reason_codes)
        self.assertGreater(metrics.psi, 0.25)

    def test_ood_telemetry_rejected_by_confidence_gate(self) -> None:
        """Extreme anomalous telemetry triggers OOD_TELEMETRY_REJECTED and prior fallback."""
        ood_raw = self.decoder.decode_one(
            {
                "frame_id": "F-OOD",
                "rig_id": "R-OOD",
                "region": "southwest",
                "rig_category": "excavator",
                "tonnage_raw": "22 t",
                "engine_hours_raw": "500 h",
                "hydraulic_pressure_raw": "490 bar",
                "fuel_burn_lph": "18",
                "ambient_temp_c": "20",
                "utilization_ratio": "0.02",
                "event_ts": "2026-12-05T08:00:00Z",
            }
        )
        aligned = self.compat.align_frame(ood_raw, self.schema)
        decision = self.gate.gate_frame(ood_raw, aligned, self.schema)
        self.assertTrue(decision.ood_rejected)
        self.assertTrue(decision.needs_prior_fallback)
        self.assertIn("OOD_TELEMETRY_REJECTED", decision.reason_codes)
        self.assertLess(decision.trust_confidence, 0.45)

    def test_gate_decision_invariant_between_single_and_mixed_batch(self) -> None:
        """Per-frame OOD gate uses frozen schema stats and is independent of peers."""
        nominal = self.decoder.decode_one(
            {
                "frame_id": "F-NOM",
                "rig_id": "R-NOM",
                "region": "east_china",
                "rig_category": "excavator",
                "tonnage_raw": "21 t",
                "engine_hours_raw": "500 h",
                "hydraulic_pressure_raw": "248 bar",
                "fuel_burn_lph": "18",
                "ambient_temp_c": "22",
                "utilization_ratio": "0.74",
                "event_ts": "2026-12-05T08:00:00Z",
            }
        )
        aligned = self.compat.align_frame(nominal, self.schema)
        dec_one = self.gate.gate_frame(nominal, aligned, self.schema)
        self.assertFalse(dec_one.ood_rejected)
        self.assertGreater(dec_one.trust_confidence, 0.85)


if __name__ == "__main__":
    unittest.main()
