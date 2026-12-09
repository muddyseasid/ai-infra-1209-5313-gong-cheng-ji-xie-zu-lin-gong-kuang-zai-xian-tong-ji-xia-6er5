"""Unit tests for effective-window contract resolution, switch, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from leasing_rec_feats.rig_schema_registry import RigSchemaRegistryService
from leasing_rec_feats.rig_schema_registry.schema_catalog import select_effective_schema

_BINS = {"hydraulic_bar": [0.0, 150.0, 280.0, 400.0]}
_STATS = {"hydraulic_bar": {"mean": 245.0, "std": 28.0, "hist": [0.2, 0.5, 0.3]}}


def _schema(sid: str, version: int, status: str, frm: str, to: str) -> dict:
    return {
        "schema_id": sid,
        "category_scope": "all_machinery",
        "version_num": version,
        "status": status,
        "effective_from": frm,
        "effective_to": to,
        "bins": _BINS,
        "baseline_stats": _STATS,
    }


class TestEffectiveWindowResolution(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        from leasing_rec_feats.core import LeaseWalVault

        self.svc = RigSchemaRegistryService(LeaseWalVault(Path(self._tmp.name) / "win.db"))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _register(self, *defs: dict) -> None:
        for d in defs:
            self.svc.register_schema(**d)

    def test_half_open_window_boundaries(self) -> None:
        v1 = self.svc.register_schema(
            **_schema("s-v1", 1, "ACTIVE", "2026-01-01T00:00:00Z", "2026-02-01T00:00:00Z")
        )
        v2_staged = self.svc.register_schema(
            **_schema("s-v2", 2, "STAGED", "2026-02-01T00:00:00Z", "2026-03-01T00:00:00Z")
        )
        schemas_staged = [v1, v2_staged]
        # Exactly at v1 start -> v1; just before v2 start -> v1.
        self.assertEqual(select_effective_schema(schemas_staged, "2026-01-01T00:00:00Z").schema_id, "s-v1")
        self.assertEqual(select_effective_schema(schemas_staged, "2026-01-31T23:59:59Z").schema_id, "s-v1")
        # A STAGED contract is never effective for online framing.
        self.assertIsNone(select_effective_schema(schemas_staged, "2026-02-01T00:00:00Z"))

        v2_active = self.svc.register_schema(
            **_schema("s-v2", 2, "ACTIVE", "2026-02-01T00:00:00Z", "2026-03-01T00:00:00Z")
        )
        schemas_active = [v1, v2_active]
        # Half-open boundary: at the v2 start instant, v2 (not v1) is the effective contract.
        self.assertEqual(select_effective_schema(schemas_active, "2026-02-01T00:00:00Z").schema_id, "s-v2")

    def test_no_effective_contract_returns_none(self) -> None:
        v1 = self.svc.register_schema(
            **_schema("s-v1", 1, "ACTIVE", "2026-01-01T00:00:00Z", "2026-02-01T00:00:00Z")
        )
        self.assertIsNone(select_effective_schema([v1], "2027-01-01T00:00:00Z"))

    def test_retired_contract_still_resolves_historical_window(self) -> None:
        # A RETIRED contract was effective during its window, so historical frames must still
        # resolve to it for replay/audit; only never-live DRAFT/STAGED contracts are excluded.
        v1 = self.svc.register_schema(
            **_schema("s-v1", 1, "RETIRED", "2026-01-01T00:00:00Z", "2026-12-31T00:00:00Z")
        )
        self.assertEqual(select_effective_schema([v1], "2026-06-01T00:00:00Z").schema_id, "s-v1")

        staged = self.svc.register_schema(
            **_schema("s-draft", 2, "STAGED", "2026-01-01T00:00:00Z", "2026-12-31T00:00:00Z")
        )
        self.assertIsNone(select_effective_schema([staged], "2026-06-01T00:00:00Z"))

    def test_service_effective_resolution_and_rollback(self) -> None:
        # v2 active Feb, v3 staged for March; promote v3 then roll back by re-promoting v2.
        self._register(
            _schema("s-v1", 1, "RETIRED", "2026-01-01T00:00:00Z", "2026-02-01T00:00:00Z"),
            _schema("s-v2", 2, "ACTIVE", "2026-02-01T00:00:00Z", "2026-03-01T00:00:00Z"),
            _schema("s-v3", 3, "STAGED", "2026-03-01T00:00:00Z", "2026-04-01T00:00:00Z"),
        )
        feb = "2026-02-15T00:00:00Z"
        mar = "2026-03-15T00:00:00Z"
        self.assertEqual(self.svc.get_effective_schema(feb).schema_id, "s-v2")
        self.assertIsNone(self.svc.get_effective_schema(mar))  # v3 still STAGED, never effective

        v3 = self.svc.get_schema("s-v3")
        self.svc.promote_schema("s-v3", expected_lock_version=v3.lock_version)
        # After promotion v3 covers March and v2 remains the only effective contract in Feb.
        self.assertEqual(self.svc.get_effective_schema(mar).schema_id, "s-v3")
        self.assertEqual(self.svc.get_effective_schema(feb).schema_id, "s-v2")

        # Rollback: re-promote v2 (its lock changed when v3 promotion retired it).
        v2 = self.svc.get_schema("s-v2")
        self.svc.promote_schema("s-v2", expected_lock_version=v2.lock_version)
        # ACTIVE pointer is back on v2; historical window resolution remains stable for Feb.
        self.assertEqual(self.svc.get_active_schema().schema_id, "s-v2")
        self.assertEqual(self.svc.get_effective_schema(feb).schema_id, "s-v2")
        # v3 is retired by the rollback but remains the historically-effective contract for its
        # March window, so replay/audit of frames emitted while v3 was live stays reproducible.
        v3_after = self.svc.get_schema("s-v3")
        self.assertEqual(v3_after.status, "RETIRED")
        march_resolved = self.svc.get_effective_schema(mar)
        self.assertEqual(march_resolved.schema_id, "s-v3")
        self.assertEqual(march_resolved.status, "RETIRED")


if __name__ == "__main__":
    unittest.main()
