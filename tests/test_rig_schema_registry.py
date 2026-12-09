"""Unit tests for rig_schema_registry subpackage ( and )."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from leasing_rec_feats.core import LeaseWalVault, OptimisticConflictError
from leasing_rec_feats.rig_schema_registry import RigSchemaRegistryService


class TestRigSchemaRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.vault = LeaseWalVault(Path(self._tmp.name) / "rig.db")
        self.svc = RigSchemaRegistryService(self.vault)
        self.bins = {"hydraulic_bar": [0.0, 150.0, 250.0, 400.0]}
        self.stats = {"hydraulic_bar": {"mean": 240.0, "std": 25.0, "hist": [0.2, 0.5, 0.3]}}

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_register_and_query_schema_digest(self) -> None:
        s1 = self.svc.register_schema(
            schema_id="v1",
            category_scope="excavator",
            version_num=1,
            status="ACTIVE",
            effective_from="2026-11-01T00:00:00Z",
            effective_to="2026-12-01T00:00:00Z",
            bins=self.bins,
            baseline_stats=self.stats,
        )
        fetched = self.svc.get_active_schema("excavator")
        self.assertIsNotNone(fetched)
        assert fetched is not None
        self.assertEqual(fetched.schema_id, "v1")
        self.assertEqual(fetched.schema_digest, s1.schema_digest)

    def test_adjacent_half_open_windows_do_not_overlap(self) -> None:
        """Half-open boundaries [t0, t1) and [t1, t2) are contiguous without overlap."""
        self.svc.register_schema(
            schema_id="v1",
            category_scope="excavator",
            version_num=1,
            status="ACTIVE",
            effective_from="2026-11-01T00:00:00Z",
            effective_to="2026-12-01T00:00:00Z",
            bins=self.bins,
            baseline_stats=self.stats,
        )
        s2 = self.svc.register_schema(
            schema_id="v2",
            category_scope="excavator",
            version_num=2,
            status="STAGED",
            effective_from="2026-12-01T00:00:00Z",
            effective_to="2027-01-01T00:00:00Z",
            bins=self.bins,
            baseline_stats=self.stats,
        )
        self.assertEqual(s2.version_num, 2)
        self.assertEqual(self.svc.check_overlaps("excavator"), [])

    def test_overlapping_utc_windows_rejected(self) -> None:
        """Overlapping active/staged UTC windows raise SCHEMA_WINDOW_OVERLAP."""
        self.svc.register_schema(
            schema_id="v1",
            category_scope="crane",
            version_num=1,
            status="ACTIVE",
            effective_from="2026-11-01T00:00:00Z",
            effective_to="2026-12-10T00:00:00Z",
            bins=self.bins,
            baseline_stats=self.stats,
        )
        with self.assertRaises(ValueError) as ctx:
            self.svc.register_schema(
                schema_id="v2",
                category_scope="crane",
                version_num=2,
                status="STAGED",
                effective_from="2026-12-05T00:00:00Z",
                effective_to="2027-01-01T00:00:00Z",
                bins=self.bins,
                baseline_stats=self.stats,
            )
        self.assertIn("SCHEMA_WINDOW_OVERLAP", str(ctx.exception))

    def test_stale_lock_version_rejected_on_promote(self) -> None:
        """Stale expected_lock_version raises OptimisticConflictError without mutating state."""
        self.svc.register_schema(
            schema_id="v1",
            category_scope="loader",
            version_num=1,
            status="ACTIVE",
            effective_from="2026-11-01T00:00:00Z",
            effective_to="2026-12-01T00:00:00Z",
            bins=self.bins,
            baseline_stats=self.stats,
        )
        self.svc.register_schema(
            schema_id="v2",
            category_scope="loader",
            version_num=2,
            status="STAGED",
            effective_from="2026-12-01T00:00:00Z",
            effective_to="2027-01-01T00:00:00Z",
            bins=self.bins,
            baseline_stats=self.stats,
        )
        with self.assertRaises(OptimisticConflictError):
            self.svc.promote_schema("v2", expected_lock_version=99)
        active = self.svc.get_active_schema("loader")
        assert active is not None
        self.assertEqual(active.schema_id, "v1")

    def test_promote_retires_previous_active_atomically(self) -> None:
        """Valid CAS promotion atomically retires prior ACTIVE schema."""
        self.svc.register_schema(
            schema_id="v1",
            category_scope="loader",
            version_num=1,
            status="ACTIVE",
            effective_from="2026-11-01T00:00:00Z",
            effective_to="2026-12-01T00:00:00Z",
            bins=self.bins,
            baseline_stats=self.stats,
        )
        s2 = self.svc.register_schema(
            schema_id="v2",
            category_scope="loader",
            version_num=2,
            status="STAGED",
            effective_from="2026-12-01T00:00:00Z",
            effective_to="2027-01-01T00:00:00Z",
            bins=self.bins,
            baseline_stats=self.stats,
        )
        receipt = self.svc.promote_schema("v2", expected_lock_version=s2.lock_version)
        self.assertEqual(receipt.previous_active_id, "v1")
        self.assertEqual(receipt.new_status, "ACTIVE")
        v1_after = self.svc.get_schema("v1")
        assert v1_after is not None
        self.assertEqual(v1_after.status, "RETIRED")

    def test_non_monotonic_bin_edges_rejected(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            self.svc.register_schema(
                schema_id="bad-bins",
                category_scope="excavator",
                version_num=1,
                status="DRAFT",
                effective_from="2026-11-01T00:00:00Z",
                effective_to="2026-12-01T00:00:00Z",
                bins={"hydraulic_bar": [0.0, 250.0, 200.0, 400.0]},
                baseline_stats=self.stats,
            )
        self.assertIn("NON_MONOTONIC_BINS", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
