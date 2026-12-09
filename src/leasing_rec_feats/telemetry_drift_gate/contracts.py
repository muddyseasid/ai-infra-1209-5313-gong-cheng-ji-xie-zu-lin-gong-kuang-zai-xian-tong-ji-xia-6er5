"""Contracts for Welford online variance, PSI/KS drift, and OOD confidence gating."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class WelfordRunningStats:
    """Numerically stable single-pass mean/variance summary avoiding catastrophic cancellation."""

    count: int
    mean: float
    m2: float
    variance: float
    std: float
    is_constant: bool


@dataclass(frozen=True)
class FeatureDriftMetrics:
    """Batch-level PSI and KS drift diagnostics for one binned feature."""

    feature_name: str
    sample_count: int
    psi: float
    ks_stat: float
    drift_status: str
    reason_codes: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class TelemetryGateDecision:
    """Per-frame OOD confidence and drift gate outcome computed independently of batch peers."""

    frame_id: str
    rig_id: str
    mahalanobis_diag: float
    trust_confidence: float
    ood_rejected: bool
    needs_prior_fallback: bool
    standardized_signals: dict[str, float]
    reason_codes: tuple[str, ...] = field(default_factory=tuple)
