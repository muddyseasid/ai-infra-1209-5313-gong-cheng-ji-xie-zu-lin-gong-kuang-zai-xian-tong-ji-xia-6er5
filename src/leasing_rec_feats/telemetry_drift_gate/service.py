"""Service facade for Welford variance tracking, PSI/KS drift, and OOD confidence gating."""

from __future__ import annotations

from typing import Sequence

from leasing_rec_feats.bucket_compat_shim.contracts import AlignedBucketFeature
from leasing_rec_feats.fleet_wire_decoder.contracts import DecodedTelemetryFrame
from leasing_rec_feats.rig_schema_registry.contracts import RigFeatureSchema

from .contracts import FeatureDriftMetrics, TelemetryGateDecision, WelfordRunningStats
from .drift_monitor import WelfordAccumulator, compute_psi_and_ks, evaluate_frame_ood_gate


class TelemetryDriftGateService:
    """Monitors online telemetry variance/drift and enforces OOD confidence gating."""

    def __init__(
        self,
        *,
        psi_warn: float = 0.15,
        psi_breach: float = 0.25,
        ks_breach: float = 0.22,
        variance_eps: float = 1e-8,
        ood_cutoff: float = 3.2,
        min_trust_confidence: float = 0.45,
    ) -> None:
        self.psi_warn = psi_warn
        self.psi_breach = psi_breach
        self.ks_breach = ks_breach
        self.variance_eps = variance_eps
        self.ood_cutoff = ood_cutoff
        self.min_trust_confidence = min_trust_confidence

    def compute_online_stats(self, values: Sequence[float | None]) -> WelfordRunningStats:
        """Compute Welford single-pass running stats for a numeric feature stream."""
        acc = WelfordAccumulator(eps=self.variance_eps)
        acc.update_many(values)
        return acc.snapshot()

    def evaluate_feature_drift(
        self,
        feature_name: str,
        aligned_frames: Sequence[AlignedBucketFeature],
        schema: RigFeatureSchema,
    ) -> FeatureDriftMetrics:
        """Evaluate PSI and KS drift for one feature across aligned frames."""
        edges = schema.bins.get(feature_name, ())
        n_bins = max(0, len(edges) - 1)
        stats = schema.baseline_stats.get(feature_name, {})
        expected_hist = stats.get("hist", [1.0 / n_bins] * n_bins if n_bins else [])

        if n_bins == 0:
            return FeatureDriftMetrics(
                feature_name=feature_name,
                sample_count=0,
                psi=0.0,
                ks_stat=0.0,
                drift_status="NO_BINS",
                reason_codes=("MISSING_SCHEMA_BINS",),
            )

        observed = [0.0] * n_bins
        valid_samples = 0
        for item in aligned_frames:
            if feature_name not in item.scalar_features:
                continue
            weights = item.bucket_weights.get(feature_name)
            if weights and len(weights) == n_bins:
                for idx, w in enumerate(weights):
                    observed[idx] += float(w)
                valid_samples += 1

        psi, ks_stat, reasons = compute_psi_and_ks(expected_hist, observed)
        reason_list = list(reasons)
        if valid_samples == 0:
            status = "EMPTY_SLICE"
        elif psi >= self.psi_breach or ks_stat >= self.ks_breach:
            status = "BREACH"
            reason_list.append("DRIFT_PSI_BREACH" if psi >= self.psi_breach else "DRIFT_KS_BREACH")
        elif psi >= self.psi_warn:
            status = "WARN"
            reason_list.append("DRIFT_PSI_WARN")
        else:
            status = "OK"

        return FeatureDriftMetrics(
            feature_name=feature_name,
            sample_count=valid_samples,
            psi=psi,
            ks_stat=ks_stat,
            drift_status=status,
            reason_codes=tuple(sorted(set(reason_list))),
        )

    def gate_frame(
        self,
        frame: DecodedTelemetryFrame,
        aligned: AlignedBucketFeature,
        schema: RigFeatureSchema,
    ) -> TelemetryGateDecision:
        """Run OOD confidence gating for one telemetry frame using frozen baseline stats."""
        return evaluate_frame_ood_gate(
            frame=frame,
            aligned=aligned,
            schema=schema,
            variance_eps=self.variance_eps,
            ood_cutoff=self.ood_cutoff,
            min_trust_confidence=self.min_trust_confidence,
        )
