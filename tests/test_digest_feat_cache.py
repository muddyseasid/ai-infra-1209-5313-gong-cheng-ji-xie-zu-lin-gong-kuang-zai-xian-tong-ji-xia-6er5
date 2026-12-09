"""Unit tests for digest_feat_cache subpackage."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from leasing_rec_feats.bucket_compat_shim.contracts import AlignedBucketFeature
from leasing_rec_feats.core import LeaseWalVault
from leasing_rec_feats.digest_feat_cache import DigestFeatCacheService, FeatureStageEdge
from leasing_rec_feats.region_prior_bank.contracts import BackfilledFeatureFrame
from leasing_rec_feats.rig_schema_registry.contracts import RigFeatureSchema
from leasing_rec_feats.telemetry_drift_gate.contracts import TelemetryGateDecision


def _schema(schema_id: str, digest: str) -> RigFeatureSchema:
    return RigFeatureSchema(
        schema_id=schema_id,
        category_scope="all_machinery",
        version_num=1,
        status="ACTIVE",
        effective_from="2026-11-01T00:00:00Z",
        effective_to="2027-01-01T00:00:00Z",
        bins={"hydraulic_bar": (0.0, 200.0, 400.0)},
        baseline_stats={"hydraulic_bar": {"mean": 240.0, "std": 25.0, "hist": [0.4, 0.6]}},
        schema_digest=digest,
        lock_version=1,
    )


class TestDigestFeatCache(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.vault = LeaseWalVault(Path(self._tmp.name) / "cache.db")
        self.svc = DigestFeatCacheService(self.vault, code_version="2026.12.01", max_entries=64)
        self.aligned = AlignedBucketFeature(
            frame_id="F-1",
            rig_id="R-1",
            target_schema_id="v1",
            source_schema_id=None,
            bucket_indices={"hydraulic_bar": 1},
            bucket_weights={"hydraulic_bar": (0.0, 1.0)},
            scalar_features={"hydraulic_bar": 245.0},
            conservation_error=0.0,
            reason_codes=(),
        )
        self.gate = TelemetryGateDecision(
            frame_id="F-1",
            rig_id="R-1",
            mahalanobis_diag=0.2,
            trust_confidence=0.95,
            ood_rejected=False,
            needs_prior_fallback=False,
            standardized_signals={"hydraulic_bar": 0.2},
            reason_codes=(),
        )
        self.backfilled = BackfilledFeatureFrame(
            frame_id="F-1",
            rig_id="R-1",
            region="east_china",
            rig_category="excavator",
            tonnage_band="medium_12_30t",
            utilization_final=0.78,
            hydraulic_bar_final=245.0,
            prior_rent_cny=1850.0,
            fallback_used=False,
            fallback_tier="DIRECT_TELEMETRY",
            trust_confidence=0.95,
            reason_codes=(),
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_store_and_memory_hit_under_matching_digest(self) -> None:
        s1 = _schema("v1", "d1")
        digest = self.svc.compute_active_digest(s1, {"psi_warn": 0.15}, "2026-12-05T08:00:00Z")
        sig = self.svc.build_frame_signature(self.aligned)
        self.svc.store(
            aligned=self.aligned,
            gate=self.gate,
            backfilled=self.backfilled,
            config_digest=digest,
            raw_signature=sig,
        )
        res = self.svc.lookup(frame_id="F-1", rig_id="R-1", config_digest=digest, raw_signature=sig)
        self.assertTrue(res.hit)
        self.assertEqual(res.status_code, "CACHE_HIT_MEMORY")
        assert res.frame is not None
        self.assertAlmostEqual(res.frame.utilization_final, 0.78, places=4)

    def test_wal_fallback_hit_after_memory_cache_reset(self) -> None:
        s1 = _schema("v1", "d1")
        digest = self.svc.compute_active_digest(s1, {"psi_warn": 0.15}, "2026-12-05T08:00:00Z")
        sig = self.svc.build_frame_signature(self.aligned)
        self.svc.store(
            aligned=self.aligned,
            gate=self.gate,
            backfilled=self.backfilled,
            config_digest=digest,
            raw_signature=sig,
        )
        fresh = DigestFeatCacheService(self.vault, code_version="2026.12.01")
        res = fresh.lookup(frame_id="F-1", rig_id="R-1", config_digest=digest, raw_signature=sig)
        self.assertTrue(res.hit)
        self.assertEqual(res.status_code, "CACHE_HIT_WAL")

    def test_schema_or_policy_change_invalidates_stale_cache(self) -> None:
        """Changing schema digest or policy invalidates prior cached frames."""
        s1 = _schema("v1", "d1")
        s2 = _schema("v2", "d2")
        d1 = self.svc.compute_active_digest(s1, {"psi_warn": 0.15}, "2026-12-05T08:00:00Z")
        d2 = self.svc.compute_active_digest(s2, {"psi_warn": 0.15}, "2026-12-05T08:00:00Z")
        sig = self.svc.build_frame_signature(self.aligned)
        self.svc.store(
            aligned=self.aligned,
            gate=self.gate,
            backfilled=self.backfilled,
            config_digest=d1,
            raw_signature=sig,
        )
        miss = self.svc.lookup(frame_id="F-1", rig_id="R-1", config_digest=d2, raw_signature=sig)
        self.assertFalse(miss.hit)
        evicted = self.svc.invalidate_on_upgrade(d2)
        self.assertEqual(evicted["memory_evicted"], 1)
        self.assertEqual(evicted["wal_evicted"], 1)

    def test_policy_hyperparameter_change_changes_digest(self) -> None:
        """Policy change alone mutates config_digest so stale entries are never reused."""
        s1 = _schema("v1", "d1")
        d_a = self.svc.compute_active_digest(s1, {"psi_warn": 0.15}, "2026-12-05T08:00:00Z")
        d_b = self.svc.compute_active_digest(s1, {"psi_warn": 0.20}, "2026-12-05T08:00:00Z")
        self.assertNotEqual(d_a, d_b)

    def test_feature_dag_cycle_detection_rejects_cycle(self) -> None:
        """Cyclic stage dependency raises FEATURE_DAG_CYCLE_DETECTED."""
        cyclic_edges = (
            FeatureStageEdge("decode", "align"),
            FeatureStageEdge("align", "gate"),
            FeatureStageEdge("gate", "decode"),
        )
        with self.assertRaises(ValueError) as ctx:
            self.svc.verify_stage_dag(cyclic_edges)
        self.assertIn("FEATURE_DAG_CYCLE_DETECTED", str(ctx.exception))

    def test_default_stage_dag_topological_order_is_acyclic(self) -> None:
        order = self.svc.stage_order
        self.assertEqual(order[0], "fleet_wire_decoder")
        self.assertEqual(order[-1], "lease_lineage_store")


if __name__ == "__main__":
    unittest.main()
