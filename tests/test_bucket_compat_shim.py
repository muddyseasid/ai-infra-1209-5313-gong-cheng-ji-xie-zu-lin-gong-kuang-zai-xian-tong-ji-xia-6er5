"""Unit tests for bucket_compat_shim subpackage ( and )."""

from __future__ import annotations

import unittest

from leasing_rec_feats.bucket_compat_shim import BucketCompatShimService
from leasing_rec_feats.fleet_wire_decoder import FleetWireDecoderService
from leasing_rec_feats.rig_schema_registry.contracts import RigFeatureSchema


def _make_schema(schema_id: str, hyd_edges: tuple[float, ...]) -> RigFeatureSchema:
    return RigFeatureSchema(
        schema_id=schema_id,
        category_scope="all_machinery",
        version_num=1,
        status="ACTIVE",
        effective_from="2026-11-01T00:00:00Z",
        effective_to="2027-01-01T00:00:00Z",
        bins={"hydraulic_bar": hyd_edges},
        baseline_stats={"hydraulic_bar": {"mean": 240.0, "std": 25.0, "hist": [0.25] * (len(hyd_edges) - 1)}},
        schema_digest=f"digest-{schema_id}",
        lock_version=1,
    )


class TestBucketCompatShim(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = BucketCompatShimService()
        self.decoder = FleetWireDecoderService()
        self.s1 = _make_schema("v1", (0.0, 150.0, 220.0, 280.0, 400.0))
        self.s2 = _make_schema("v2", (0.0, 120.0, 190.0, 240.0, 290.0, 400.0))

    def test_piecewise_overlap_matrix_conserves_probability_mass(self) -> None:
        plan = self.svc.build_compat_plan(self.s1, self.s2)
        self.assertLess(plan.max_row_drift, 1e-9)
        remapped = self.svc.bridge_histogram([0.10, 0.30, 0.45, 0.15], "hydraulic_bar", plan)
        self.assertEqual(len(remapped), 5)
        self.assertAlmostEqual(sum(remapped), 1.0, places=9)

    def test_out_of_range_tail_clamping_conserves_mass(self) -> None:
        narrow = _make_schema("narrow", (100.0, 200.0, 300.0))
        plan = self.svc.build_compat_plan(self.s1, narrow)
        remapped = self.svc.bridge_histogram([0.25, 0.25, 0.25, 0.25], "hydraulic_bar", plan)
        self.assertEqual(len(remapped), 2)
        self.assertAlmostEqual(sum(remapped), 1.0, places=9)

    def test_zero_histogram_returns_safe_uniform_fallback(self) -> None:
        plan = self.svc.build_compat_plan(self.s1, self.s2)
        remapped = self.svc.bridge_histogram([0.0, 0.0, 0.0, 0.0], "hydraulic_bar", plan)
        self.assertAlmostEqual(sum(remapped), 1.0, places=9)
        self.assertAlmostEqual(remapped[0], 0.2, places=6)

    def test_causal_oof_quantile_fit_ignores_future_and_eval_leakage(self) -> None:
        """Modifying eval or future post-cutoff frames never alters train quantile edges."""
        base_rows = [
            ("F1", "R1", "220 bar", "2026-12-05T06:00:00Z", "train"),
            ("F2", "R2", "240 bar", "2026-12-05T06:30:00Z", "train"),
            ("F3", "R3", "260 bar", "2026-12-05T07:00:00Z", "train"),
            ("F4", "R4", "280 bar", "2026-12-05T07:30:00Z", "train"),
        ]
        eval_future_a = base_rows + [
            ("F5", "R5", "450 bar", "2026-12-05T07:45:00Z", "eval"),
            ("F6", "R6", "480 bar", "2026-12-05T09:00:00Z", "train"),
        ]
        eval_future_b = base_rows + [
            ("F5", "R5", "50 bar", "2026-12-05T07:45:00Z", "eval"),
            ("F6", "R6", "60 bar", "2026-12-05T09:00:00Z", "train"),
        ]

        def _decode_all(items: list[tuple[str, str, str, str, str]]):
            return [
                self.decoder.decode_one(
                    {
                        "frame_id": fid,
                        "rig_id": rid,
                        "region": "east_china",
                        "rig_category": "excavator",
                        "tonnage_raw": "20 t",
                        "engine_hours_raw": "500 h",
                        "hydraulic_pressure_raw": press,
                        "fuel_burn_lph": "15",
                        "ambient_temp_c": "20",
                        "utilization_ratio": "0.70",
                        "event_ts": ts,
                        "split_tag": split,
                    }
                )
                for fid, rid, press, ts, split in items
            ]

        fit_a = self.svc.fit_causal_quantiles(
            _decode_all(eval_future_a), "hydraulic_bar", "2026-12-05T08:00:00Z", num_bins=3
        )
        fit_b = self.svc.fit_causal_quantiles(
            _decode_all(eval_future_b), "hydraulic_bar", "2026-12-05T08:00:00Z", num_bins=3
        )
        self.assertEqual(fit_a.edges, fit_b.edges)
        self.assertEqual(fit_a.oof_fold_means, fit_b.oof_fold_means)
        self.assertEqual(fit_a.excluded_eval_count, 1)
        self.assertEqual(fit_a.excluded_future_count, 1)

    def test_batch_one_vs_mixed_batch_alignment_invariance(self) -> None:
        """Single-frame alignment matches mixed-batch alignment identically."""
        frames = [
            self.decoder.decode_one(
                {
                    "frame_id": f"F-{i}",
                    "rig_id": f"R-{i}",
                    "region": "east_china",
                    "rig_category": "excavator",
                    "tonnage_raw": "20 t",
                    "engine_hours_raw": "500 h",
                    "hydraulic_pressure_raw": press,
                    "fuel_burn_lph": "15",
                    "ambient_temp_c": "20",
                    "utilization_ratio": "0.70",
                    "event_ts": "2026-12-05T07:00:00Z",
                }
            )
            for i, press in enumerate(["235 bar", "N/A", "285 bar"])
        ]
        mixed = self.svc.align_batch(frames, self.s2, source_schema=self.s1)
        singles = [self.svc.align_frame(f, self.s2, source_schema=self.s1) for f in frames]
        for s_item, m_item in zip(singles, mixed):
            self.assertEqual(s_item.bucket_indices, m_item.bucket_indices)
            self.assertEqual(s_item.bucket_weights, m_item.bucket_weights)
            self.assertEqual(s_item.reason_codes, m_item.reason_codes)

    def test_missing_signal_produces_diagnostic_reason_and_unit_sum(self) -> None:
        frame = self.decoder.decode_one(
            {
                "frame_id": "F-MISS",
                "rig_id": "R-MISS",
                "region": "east_china",
                "rig_category": "excavator",
                "tonnage_raw": "20 t",
                "engine_hours_raw": "500 h",
                "hydraulic_pressure_raw": "N/A",
                "fuel_burn_lph": "15",
                "ambient_temp_c": "20",
                "utilization_ratio": "0.70",
                "event_ts": "2026-12-05T07:00:00Z",
            }
        )
        aligned = self.svc.align_frame(frame, self.s2)
        self.assertIn("MISSING_BIN_SIGNAL_HYDRAULIC_BAR", aligned.reason_codes)
        self.assertLess(aligned.conservation_error, 1e-9)


if __name__ == "__main__":
    unittest.main()
