"""Welford online variance, PSI/KS divergence metrics, and OOD confidence gating."""

from __future__ import annotations

import math
from typing import Sequence

from leasing_rec_feats.bucket_compat_shim.contracts import AlignedBucketFeature
from leasing_rec_feats.fleet_wire_decoder.contracts import DecodedTelemetryFrame
from leasing_rec_feats.rig_schema_registry.contracts import RigFeatureSchema

from .contracts import FeatureDriftMetrics, TelemetryGateDecision, WelfordRunningStats


class WelfordAccumulator:
    """Single-pass Welford accumulator preventing E[x^2]-E[x]^2 cancellation and 0-var division."""

    def __init__(self, eps: float = 1e-8) -> None:
        self._count = 0
        self._mean = 0.0
        self._m2 = 0.0
        self._eps = max(1e-12, float(eps))

    def update(self, value: float) -> None:
        """Incorporate one finite observation into running mean and M2."""
        x = float(value)
        if math.isnan(x) or math.isinf(x):
            return
        self._count += 1
        delta = x - self._mean
        self._mean += delta / self._count
        delta2 = x - self._mean
        self._m2 += delta * delta2

    def update_many(self, values: Sequence[float | None]) -> None:
        """Incorporate a sequence of values, ignoring None/non-finite sentinels."""
        for v in values:
            if v is not None:
                self.update(float(v))

    def snapshot(self) -> WelfordRunningStats:
        """Return immutable running mean, variance, and stabilized standard deviation."""
        if self._count == 0:
            return WelfordRunningStats(
                count=0,
                mean=0.0,
                m2=0.0,
                variance=0.0,
                std=math.sqrt(self._eps),
                is_constant=True,
            )
        var = max(0.0, self._m2 / self._count)
        std = math.sqrt(var + self._eps)
        return WelfordRunningStats(
            count=self._count,
            mean=self._mean,
            m2=self._m2,
            variance=var,
            std=std,
            is_constant=(var <= self._eps),
        )


def compute_psi_and_ks(
    expected_probs: Sequence[float],
    actual_counts: Sequence[float],
    floor: float = 1e-6,
) -> tuple[float, float, tuple[str, ...]]:
    """Compute smoothed PSI and two-distribution KS statistic with empty-slice guard."""
    reasons: list[str] = []
    n_bins = len(expected_probs)
    if n_bins == 0 or len(actual_counts) != n_bins:
        return 0.0, 0.0, ("EMPTY_HISTOGRAM_DEF",)

    total_actual = sum(max(0.0, float(c)) for c in actual_counts)
    if total_actual <= 0.0:
        return 0.0, 0.0, ("EMPTY_ACTUAL_SLICE",)

    exp_sum = sum(max(0.0, float(p)) for p in expected_probs)
    if exp_sum <= 0.0:
        reasons.append("EMPTY_EXPECTED_BASELINE")
        exp_norm = [1.0 / n_bins] * n_bins
    else:
        exp_norm = [max(0.0, float(p)) / exp_sum for p in expected_probs]

    act_norm = [max(0.0, float(c)) / total_actual for c in actual_counts]

    psi = 0.0
    cdf_exp = 0.0
    cdf_act = 0.0
    ks_max = 0.0
    zero_bins = 0

    for p_exp, p_act in zip(exp_norm, act_norm):
        if p_act == 0.0:
            zero_bins += 1
        p_e = max(floor, p_exp)
        p_a = max(floor, p_act)
        psi += (p_a - p_e) * math.log(p_a / p_e)
        cdf_exp += p_exp
        cdf_act += p_act
        ks_max = max(ks_max, abs(cdf_act - cdf_exp))

    if zero_bins > 0:
        reasons.append("SPARSE_ZERO_COUNT_BINS")
    return round(max(0.0, psi), 6), round(ks_max, 6), tuple(sorted(set(reasons)))


def evaluate_frame_ood_gate(
    frame: DecodedTelemetryFrame,
    aligned: AlignedBucketFeature,
    schema: RigFeatureSchema,
    *,
    variance_eps: float = 1e-8,
    ood_cutoff: float = 3.2,
    min_trust_confidence: float = 0.45,
) -> TelemetryGateDecision:
    """Score one frame strictly against frozen schema baseline stats (batch=1 invariant)."""
    standardized: dict[str, float] = {}
    sq_sum = 0.0
    used_dims = 0
    reasons = list(aligned.reason_codes)

    for feat_name, stats in sorted(schema.baseline_stats.items()):
        val = aligned.scalar_features.get(feat_name)
        if val is None:
            continue
        mean = float(stats.get("mean", 0.0))
        std_raw = float(stats.get("std", 1.0))
        denom = math.sqrt(max(0.0, std_raw * std_raw) + max(1e-12, variance_eps))
        z = (float(val) - mean) / denom
        standardized[feat_name] = round(z, 6)
        sq_sum += z * z
        used_dims += 1

    total_dims = max(1, len(schema.baseline_stats))
    coverage = used_dims / total_dims
    if used_dims == 0:
        diag_dist = float(ood_cutoff) * 2.0
        trust = 0.0
        reasons.append("EMPTY_SIGNAL_FRAME")
    else:
        diag_dist = math.sqrt(sq_sum / used_dims)
        raw_trust = math.exp(-0.35 * (sq_sum / used_dims)) * coverage
        trust = round(min(1.0, max(0.0, raw_trust)), 6)

    ood_rejected = diag_dist > ood_cutoff or trust < min_trust_confidence or used_dims == 0
    if diag_dist > ood_cutoff:
        reasons.append("OOD_TELEMETRY_REJECTED")
    if trust < min_trust_confidence:
        reasons.append("LOW_TRUST_CONFIDENCE")
    if frame.is_degraded and not ood_rejected and coverage < 1.0:
        reasons.append("PARTIAL_TELEMETRY_COVERAGE")

    needs_fallback = ood_rejected or coverage < 1.0 or frame.is_degraded
    return TelemetryGateDecision(
        frame_id=frame.frame_id,
        rig_id=frame.rig_id,
        mahalanobis_diag=round(diag_dist, 6),
        trust_confidence=trust,
        ood_rejected=ood_rejected,
        needs_prior_fallback=needs_fallback,
        standardized_signals=standardized,
        reason_codes=tuple(sorted(set(reasons))),
    )


class StreamingDriftAccumulator:
    """Single-pass, fixed-memory histogram accumulator for batch-level PSI/KS drift.

    Only one weighted histogram per binned feature is retained, so peak memory is bounded by
    the schema bin count rather than the number of frames. Order of accumulation only sums
    non-negative weights, hence the snapshot is invariant to frame reordering.
    """

    def __init__(self, schema: RigFeatureSchema) -> None:
        self._schema = schema
        self._hist: dict[str, list[float]] = {}
        self._counts: dict[str, int] = {}
        for feat_name, edges in schema.bins.items():
            n_bins = max(0, len(edges) - 1)
            self._hist[feat_name] = [0.0] * n_bins
            self._counts[feat_name] = 0

    def add(self, aligned: AlignedBucketFeature) -> None:
        """Fold one aligned frame's soft bucket weights into the running histograms."""
        for feat_name, weights in aligned.bucket_weights.items():
            hist = self._hist.get(feat_name)
            if hist is None or len(weights) != len(hist):
                continue
            if feat_name not in aligned.scalar_features:
                continue
            for idx, weight in enumerate(weights):
                hist[idx] += float(weight)
            self._counts[feat_name] += 1

    def snapshot(
        self,
        *,
        psi_warn: float,
        psi_breach: float,
        ks_breach: float,
    ) -> dict[str, FeatureDriftMetrics]:
        """Produce per-feature drift metrics from accumulated histograms."""
        out: dict[str, FeatureDriftMetrics] = {}
        for feat_name in sorted(self._schema.bins):
            edges = self._schema.bins.get(feat_name, ())
            n_bins = max(0, len(edges) - 1)
            stats = self._schema.baseline_stats.get(feat_name, {})
            expected_hist = stats.get("hist", [1.0 / n_bins] * n_bins if n_bins else [])
            observed = self._hist[feat_name]
            valid_samples = self._counts[feat_name]

            if n_bins == 0:
                out[feat_name] = FeatureDriftMetrics(
                    feature_name=feat_name,
                    sample_count=0,
                    psi=0.0,
                    ks_stat=0.0,
                    drift_status="NO_BINS",
                    reason_codes=("MISSING_SCHEMA_BINS",),
                )
                continue

            psi, ks_stat, reasons = compute_psi_and_ks(expected_hist, observed)
            reason_list = list(reasons)
            if valid_samples == 0:
                status = "EMPTY_SLICE"
            elif psi >= psi_breach or ks_stat >= ks_breach:
                status = "BREACH"
                reason_list.append("DRIFT_PSI_BREACH" if psi >= psi_breach else "DRIFT_KS_BREACH")
            elif psi >= psi_warn:
                status = "WARN"
                reason_list.append("DRIFT_PSI_WARN")
            else:
                status = "OK"

            out[feat_name] = FeatureDriftMetrics(
                feature_name=feat_name,
                sample_count=valid_samples,
                psi=psi,
                ks_stat=ks_stat,
                drift_status=status,
                reason_codes=tuple(sorted(set(reason_list))),
            )
        return out
