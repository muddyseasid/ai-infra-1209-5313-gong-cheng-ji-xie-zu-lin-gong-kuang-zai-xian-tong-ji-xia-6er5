"""Data contracts for cross-version quantile bucket remapping and causal splits."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class AlignedBucketFeature:
    """Remapped target-schema feature vector for one telemetry frame."""

    frame_id: str
    rig_id: str
    target_schema_id: str
    source_schema_id: str | None
    bucket_indices: dict[str, int]
    bucket_weights: dict[str, tuple[float, ...]]
    scalar_features: dict[str, float]
    conservation_error: float
    reason_codes: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class BucketCompatPlan:
    """Precomputed piecewise overlap mapping matrix between source and target schema bins."""

    source_schema_id: str
    target_schema_id: str
    feature_matrices: dict[str, tuple[tuple[float, ...], ...]]
    max_row_drift: float


@dataclass(frozen=True)
class CausalQuantileFit:
    """Quantile bin edges fitted strictly on causal pre-cutoff training telemetry."""

    feature_name: str
    cutoff_ts_utc: str
    train_sample_count: int
    excluded_future_count: int
    excluded_eval_count: int
    edges: tuple[float, ...]
    oof_fold_means: tuple[float, ...]
