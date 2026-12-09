"""Unit tests for region_prior_bank subpackage."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from leasing_rec_feats.core import LeaseWalVault
from leasing_rec_feats.fleet_wire_decoder import FleetWireDecoderService
from leasing_rec_feats.region_prior_bank import RegionPriorBankService
from leasing_rec_feats.telemetry_drift_gate.contracts import TelemetryGateDecision


class TestRegionPriorBank(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.vault = LeaseWalVault(Path(self._tmp.name) / "priors.db")
        self.decoder = FleetWireDecoderService()
        self.region_defaults = {
            "east_china": {"base_utilization": 0.74, "avg_daily_rent_cny": 1850.0, "hydraulic_bar_nominal": 245.0},
            "southwest": {"base_utilization": 0.68, "avg_daily_rent_cny": 2120.0, "hydraulic_bar_nominal": 265.0},
        }
        self.svc = RegionPriorBankService(self.vault, self.region_defaults, smoothing_alpha=10.0, num_folds=5)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_causal_oof_prior_fitting_blocks_eval_and_future_leakage(self) -> None:
        """Eval and future post-cutoff frames do not alter regional OOF priors."""
        base = [
            {
                "frame_id": "F-1",
                "rig_id": "RIG-A",
                "region": "east_china",
                "rig_category": "excavator",
                "tonnage_raw": "20 t",
                "engine_hours_raw": "500 h",
                "hydraulic_pressure_raw": "240 bar",
                "fuel_burn_lph": "18",
                "ambient_temp_c": "22",
                "utilization_ratio": "0.80",
                "event_ts": "2026-12-05T07:00:00Z",
                "split_tag": "train",
            }
        ]
        with_leak_a = base + [
            {
                "frame_id": "F-2",
                "rig_id": "RIG-B",
                "region": "east_china",
                "rig_category": "excavator",
                "tonnage_raw": "20 t",
                "engine_hours_raw": "500 h",
                "hydraulic_pressure_raw": "240 bar",
                "fuel_burn_lph": "18",
                "ambient_temp_c": "22",
                "utilization_ratio": "0.99",
                "event_ts": "2026-12-05T07:30:00Z",
                "split_tag": "eval",
            },
            {
                "frame_id": "F-3",
                "rig_id": "RIG-C",
                "region": "east_china",
                "rig_category": "excavator",
                "tonnage_raw": "20 t",
                "engine_hours_raw": "500 h",
                "hydraulic_pressure_raw": "240 bar",
                "fuel_burn_lph": "18",
                "ambient_temp_c": "22",
                "utilization_ratio": "0.10",
                "event_ts": "2026-12-05T09:00:00Z",
                "split_tag": "train",
            },
        ]
        with_leak_b = base + [
            {
                "frame_id": "F-2",
                "rig_id": "RIG-B",
                "region": "east_china",
                "rig_category": "excavator",
                "tonnage_raw": "20 t",
                "engine_hours_raw": "500 h",
                "hydraulic_pressure_raw": "240 bar",
                "fuel_burn_lph": "18",
                "ambient_temp_c": "22",
                "utilization_ratio": "0.05",
                "event_ts": "2026-12-05T07:30:00Z",
                "split_tag": "eval",
            }
        ]
        p_a = self.svc.refresh_priors([self.decoder.decode_one(x) for x in with_leak_a], "2026-12-05T08:00:00Z")
        p_b = self.svc.refresh_priors([self.decoder.decode_one(x) for x in with_leak_b], "2026-12-05T08:00:00Z")
        key = "east_china|excavator|medium_12_30t"
        self.assertEqual(p_a[key].prior_utilization, p_b[key].prior_utilization)
        self.assertEqual(p_a[key].sample_count, 1)

    def test_hierarchical_fallback_for_unknown_region_and_category(self) -> None:
        """Empty history & unseen region/category gracefully resolves to Tier 5 global baseline."""
        self.svc.refresh_priors([], "2026-12-05T08:00:00Z")
        frame = self.decoder.decode_one(
            {
                "frame_id": "F-UNK",
                "rig_id": "RIG-UNK",
                "region": "plateau_zone",
                "rig_category": "tunnel_borer",
                "tonnage_raw": "N/A",
                "engine_hours_raw": "N/A",
                "hydraulic_pressure_raw": "N/A",
                "fuel_burn_lph": "N/A",
                "ambient_temp_c": "10",
                "utilization_ratio": "N/A",
                "event_ts": "2026-12-05T08:30:00Z",
            }
        )
        gate = TelemetryGateDecision(
            frame_id="F-UNK",
            rig_id="RIG-UNK",
            mahalanobis_diag=6.4,
            trust_confidence=0.0,
            ood_rejected=True,
            needs_prior_fallback=True,
            standardized_signals={},
            reason_codes=("EMPTY_SIGNAL_FRAME",),
        )
        backfilled = self.svc.resolve_fallback(frame, gate)
        self.assertTrue(backfilled.fallback_used)
        self.assertEqual(backfilled.fallback_tier, "TIER_5_GLOBAL_BASELINE")
        self.assertIn("BACKFILL_TIER_5_GLOBAL_BASELINE", backfilled.reason_codes)

    def test_ood_rejected_frame_uses_region_category_prior(self) -> None:
        """OOD frame overrides corrupted sensor reading with regional prior."""
        self.svc.refresh_priors([], "2026-12-05T08:00:00Z")
        frame = self.decoder.decode_one(
            {
                "frame_id": "F-OOD-2",
                "rig_id": "RIG-SW-2",
                "region": "southwest",
                "rig_category": "excavator",
                "tonnage_raw": "22 t",
                "engine_hours_raw": "100420 h",
                "hydraulic_pressure_raw": "980 MPa",
                "fuel_burn_lph": "190",
                "ambient_temp_c": "80",
                "utilization_ratio": "0.99",
                "event_ts": "2026-12-05T08:30:00Z",
            }
        )
        gate = TelemetryGateDecision(
            frame_id="F-OOD-2",
            rig_id="RIG-SW-2",
            mahalanobis_diag=5.1,
            trust_confidence=0.12,
            ood_rejected=True,
            needs_prior_fallback=True,
            standardized_signals={"utilization_ratio": 2.7},
            reason_codes=("OOD_TELEMETRY_REJECTED",),
        )
        backfilled = self.svc.resolve_fallback(frame, gate)
        self.assertTrue(backfilled.fallback_used)
        self.assertEqual(backfilled.fallback_tier, "TIER_3_REGION_BASELINE")
        self.assertAlmostEqual(backfilled.utilization_final, 0.68, places=4)
        self.assertAlmostEqual(backfilled.hydraulic_bar_final, 265.0, places=4)

    def test_partial_degraded_frame_blends_with_trust_weight(self) -> None:
        self.svc.refresh_priors([], "2026-12-05T08:00:00Z")
        frame = self.decoder.decode_one(
            {
                "frame_id": "F-PART",
                "rig_id": "RIG-EC-1",
                "region": "east_china",
                "rig_category": "excavator",
                "tonnage_raw": "20 t",
                "engine_hours_raw": "500 h",
                "hydraulic_pressure_raw": "240 bar",
                "fuel_burn_lph": "N/A",
                "ambient_temp_c": "20",
                "utilization_ratio": "0.90",
                "event_ts": "2026-12-05T08:15:00Z",
            }
        )
        gate = TelemetryGateDecision(
            frame_id="F-PART",
            rig_id="RIG-EC-1",
            mahalanobis_diag=1.1,
            trust_confidence=0.60,
            ood_rejected=False,
            needs_prior_fallback=True,
            standardized_signals={"hydraulic_bar": -0.2},
            reason_codes=("PARTIAL_TELEMETRY_COVERAGE",),
        )
        backfilled = self.svc.resolve_fallback(frame, gate)
        expected = 0.60 * 0.90 + 0.40 * 0.74
        self.assertAlmostEqual(backfilled.utilization_final, expected, places=4)
        self.assertIn("BLENDED_TIER_3_REGION_BASELINE", backfilled.reason_codes)

    def test_clean_high_trust_frame_keeps_direct_telemetry(self) -> None:
        self.svc.refresh_priors([], "2026-12-05T08:00:00Z")
        frame = self.decoder.decode_one(
            {
                "frame_id": "F-CLEAN",
                "rig_id": "RIG-EC-9",
                "region": "east_china",
                "rig_category": "excavator",
                "tonnage_raw": "21 t",
                "engine_hours_raw": "500 h",
                "hydraulic_pressure_raw": "245 bar",
                "fuel_burn_lph": "18",
                "ambient_temp_c": "22",
                "utilization_ratio": "0.79",
                "event_ts": "2026-12-05T08:15:00Z",
            }
        )
        gate = TelemetryGateDecision(
            frame_id="F-CLEAN",
            rig_id="RIG-EC-9",
            mahalanobis_diag=0.3,
            trust_confidence=0.96,
            ood_rejected=False,
            needs_prior_fallback=False,
            standardized_signals={"hydraulic_bar": 0.0, "utilization_ratio": 0.7},
            reason_codes=(),
        )
        backfilled = self.svc.resolve_fallback(frame, gate)
        self.assertFalse(backfilled.fallback_used)
        self.assertEqual(backfilled.fallback_tier, "DIRECT_TELEMETRY")
        self.assertAlmostEqual(backfilled.utilization_final, 0.79, places=4)

    def test_priors_persist_across_service_reinstantiation(self) -> None:
        self.svc.refresh_priors([], "2026-12-05T08:00:00Z")
        reloaded = RegionPriorBankService(self.vault, self.region_defaults)
        bank = reloaded.load_priors()
        self.assertIn("east_china|*|*", bank)
        self.assertAlmostEqual(bank["east_china|*|*"].prior_rent_cny, 1850.0, places=2)


if __name__ == "__main__":
    unittest.main()
