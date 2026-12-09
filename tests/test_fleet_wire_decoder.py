"""Unit tests for fleet_wire_decoder subpackage."""

from __future__ import annotations

import unittest

from leasing_rec_feats.fleet_wire_decoder import FleetWireDecoderService, RawTelemetryPacket


class TestFleetWireDecoder(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = FleetWireDecoderService()

    def test_unit_conversions_mpa_kg_and_hours(self) -> None:
        pkt = RawTelemetryPacket.from_dict(
            {
                "frame_id": "F-1",
                "rig_id": "RIG-1",
                "region": "east_china",
                "rig_category": "excavator",
                "tonnage_raw": "20500 kg",
                "engine_hours_raw": "360 min",
                "hydraulic_pressure_raw": "24.5 MPa",
                "fuel_burn_lph": "18.2 l/h",
                "ambient_temp_c": "23.0 C",
                "utilization_ratio": "75%",
                "event_ts": "2026-12-05T07:00:00Z",
                "split_tag": "train",
            }
        )
        frame = self.svc.decode_one(pkt)
        self.assertFalse(frame.is_degraded)
        self.assertAlmostEqual(frame.tonnage_tons or 0.0, 20.5, places=4)
        self.assertAlmostEqual(frame.engine_hours or 0.0, 6.0, places=4)
        self.assertAlmostEqual(frame.hydraulic_bar or 0.0, 245.0, places=4)
        self.assertAlmostEqual(frame.utilization_ratio or 0.0, 0.75, places=4)

    def test_fullwidth_nfkc_and_comma_normalization(self) -> None:
        frame = self.svc.decode_one(
            {
                "frame_id": "F-2",
                "rig_id": "RIG-2",
                "region": "southwest",
                "rig_category": "crane",
                "tonnage_raw": "５０．０ 吨",
                "engine_hours_raw": "1,250.5 小时",
                "hydraulic_pressure_raw": "260 bar",
                "fuel_burn_lph": "22.0",
                "ambient_temp_c": "15.0",
                "utilization_ratio": "0.68",
                "event_ts": "2026-12-05T15:00:00+08:00",
            }
        )
        self.assertFalse(frame.is_degraded)
        self.assertEqual(frame.event_ts_utc, "2026-12-05T07:00:00Z")
        self.assertAlmostEqual(frame.tonnage_tons or 0.0, 50.0, places=4)
        self.assertAlmostEqual(frame.engine_hours or 0.0, 1250.5, places=4)

    def test_null_sentinels_rejected_with_reason_codes(self) -> None:
        frame = self.svc.decode_one(
            {
                "frame_id": "F-3",
                "rig_id": "RIG-3",
                "region": "north_china",
                "rig_category": "loader",
                "tonnage_raw": "15 t",
                "engine_hours_raw": "NULL",
                "hydraulic_pressure_raw": "N/A",
                "fuel_burn_lph": "-",
                "ambient_temp_c": "5.0",
                "utilization_ratio": "0.55",
                "event_ts": "2026-12-05T08:00:00Z",
            }
        )
        self.assertTrue(frame.is_degraded)
        self.assertIn("MISSING_ENGINE_HOURS", frame.reason_codes)
        self.assertIn("MISSING_HYDRAULIC_BAR", frame.reason_codes)
        self.assertIn("MISSING_FUEL_BURN_LPH", frame.reason_codes)

    def test_out_of_physical_bounds_flagged(self) -> None:
        frame = self.svc.decode_one(
            {
                "frame_id": "F-4",
                "rig_id": "RIG-4",
                "region": "south_china",
                "rig_category": "excavator",
                "tonnage_raw": "-3.0 t",
                "engine_hours_raw": "100 h",
                "hydraulic_pressure_raw": "900 MPa",
                "fuel_burn_lph": "12.0",
                "ambient_temp_c": "25.0",
                "utilization_ratio": "1.45",
                "event_ts": "2026-12-05T08:00:00Z",
            }
        )
        self.assertTrue(frame.is_degraded)
        self.assertIn("OUT_OF_RANGE_TONNAGE_TONS", frame.reason_codes)
        self.assertIn("OUT_OF_RANGE_HYDRAULIC_BAR", frame.reason_codes)
        self.assertIn("OUT_OF_RANGE_UTILIZATION_RATIO", frame.reason_codes)

    def test_unknown_unit_and_nonfinite_float_handled(self) -> None:
        frame = self.svc.decode_one(
            {
                "frame_id": "F-5",
                "rig_id": "RIG-5",
                "region": "east_china",
                "rig_category": "bulldozer",
                "tonnage_raw": "20.0 t",
                "engine_hours_raw": float("nan"),
                "hydraulic_pressure_raw": "240 xyz",
                "fuel_burn_lph": "16.0",
                "ambient_temp_c": "20.0",
                "utilization_ratio": "0.60",
                "event_ts": "bad-ts",
            }
        )
        self.assertIn("MALFORMED_ENGINE_HOURS", frame.reason_codes)
        self.assertIn("UNKNOWN_UNIT_HYDRAULIC_BAR", frame.reason_codes)
        self.assertIn("MALFORMED_EVENT_TS", frame.reason_codes)

    def test_batch_decoding_counts_and_histogram(self) -> None:
        batch = self.svc.decode_batch(
            "b-1",
            [
                {
                    "frame_id": "F-OK",
                    "rig_id": "R-1",
                    "region": "east_china",
                    "rig_category": "excavator",
                    "tonnage_raw": "20 t",
                    "engine_hours_raw": "500 h",
                    "hydraulic_pressure_raw": "240 bar",
                    "fuel_burn_lph": "15",
                    "ambient_temp_c": "22",
                    "utilization_ratio": "0.70",
                    "event_ts": "2026-12-05T08:00:00Z",
                },
                {
                    "frame_id": "F-BAD",
                    "rig_id": "R-2",
                    "region": "east_china",
                    "rig_category": "excavator",
                    "tonnage_raw": "N/A",
                    "engine_hours_raw": "500 h",
                    "hydraulic_pressure_raw": "240 bar",
                    "fuel_burn_lph": "15",
                    "ambient_temp_c": "22",
                    "utilization_ratio": "0.70",
                    "event_ts": "2026-12-05T08:00:00Z",
                },
            ],
        )
        self.assertEqual(batch.clean_count, 1)
        self.assertEqual(batch.degraded_count, 1)
        self.assertEqual(batch.reason_histogram["MISSING_TONNAGE_TONS"], 1)


if __name__ == "__main__":
    unittest.main()
