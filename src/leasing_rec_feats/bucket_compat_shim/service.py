"""Service facade for cross-version quantile bucket alignment and causal edge calibration."""

from __future__ import annotations

from typing import Sequence

from leasing_rec_feats.fleet_wire_decoder.contracts import DecodedTelemetryFrame
from leasing_rec_feats.rig_schema_registry.contracts import RigFeatureSchema

from .contracts import AlignedBucketFeature, BucketCompatPlan, CausalQuantileFit
from .quantile_remapper import (
    compute_piecewise_overlap_matrix,
    fit_causal_quantile_edges,
    map_value_with_compat,
    remap_histogram,
)


class BucketCompatShimService:
    """Bridges telemetry signals across machinery schema bin versions without batch coupling."""

    def build_compat_plan(
        self,
        source_schema: RigFeatureSchema,
        target_schema: RigFeatureSchema,
    ) -> BucketCompatPlan:
        """Precompute piecewise overlap matrices for all shared binned features."""
        matrices: dict[str, tuple[tuple[float, ...], ...]] = {}
        max_drift = 0.0
        for feat_name, dst_edges in sorted(target_schema.bins.items()):
            src_edges = source_schema.bins.get(feat_name)
            if src_edges is None:
                continue
            mat = compute_piecewise_overlap_matrix(src_edges, dst_edges)
            for row in mat:
                max_drift = max(max_drift, abs(sum(row) - 1.0))
            matrices[feat_name] = mat

        return BucketCompatPlan(
            source_schema_id=source_schema.schema_id,
            target_schema_id=target_schema.schema_id,
            feature_matrices=matrices,
            max_row_drift=max_drift,
        )

    def bridge_histogram(
        self,
        src_hist: Sequence[float],
        feat_name: str,
        plan: BucketCompatPlan,
    ) -> tuple[float, ...]:
        """Remap an aggregate source-schema histogram onto target-schema bins."""
        matrix = plan.feature_matrices.get(feat_name)
        if matrix is None:
            raise KeyError(f"MISSING_COMPAT_FEATURE: {feat_name}")
        return remap_histogram(src_hist, matrix)

    def align_frame(
        self,
        frame: DecodedTelemetryFrame,
        target_schema: RigFeatureSchema,
        source_schema: RigFeatureSchema | None = None,
        plan: BucketCompatPlan | None = None,
    ) -> AlignedBucketFeature:
        """Align a single telemetry frame to target_schema deterministically (batch=1 invariant)."""
        if source_schema is not None and plan is None:
            plan = self.build_compat_plan(source_schema, target_schema)

        indices: dict[str, int] = {}
        weights: dict[str, tuple[float, ...]] = {}
        scalars: dict[str, float] = {}
        reasons = list(frame.reason_codes)
        max_err = 0.0

        for feat_name, dst_edges in sorted(target_schema.bins.items()):
            val = getattr(frame, feat_name, None)
            if val is None:
                reasons.append(f"MISSING_BIN_SIGNAL_{feat_name.upper()}")
            else:
                scalars[feat_name] = float(val)

            src_edges = source_schema.bins.get(feat_name) if source_schema else None
            mat = plan.feature_matrices.get(feat_name) if plan else None
            idx, dist, err = map_value_with_compat(
                val,
                dst_edges,
                overlap_matrix=mat,
                src_edges=src_edges,
            )
            indices[feat_name] = idx
            weights[feat_name] = dist
            max_err = max(max_err, err)

        return AlignedBucketFeature(
            frame_id=frame.frame_id,
            rig_id=frame.rig_id,
            target_schema_id=target_schema.schema_id,
            source_schema_id=source_schema.schema_id if source_schema else None,
            bucket_indices=indices,
            bucket_weights=weights,
            scalar_features=scalars,
            conservation_error=max_err,
            reason_codes=tuple(sorted(set(reasons))),
        )

    def align_batch(
        self,
        frames: Sequence[DecodedTelemetryFrame],
        target_schema: RigFeatureSchema,
        source_schema: RigFeatureSchema | None = None,
    ) -> tuple[AlignedBucketFeature, ...]:
        """Align a batch frame-by-frame using identical frozen schema statistics."""
        plan = self.build_compat_plan(source_schema, target_schema) if source_schema else None
        return tuple(
            self.align_frame(frame, target_schema, source_schema=source_schema, plan=plan)
            for frame in frames
        )

    def fit_causal_quantiles(
        self,
        frames: Sequence[DecodedTelemetryFrame],
        feature_name: str,
        cutoff_ts_utc: str,
        num_bins: int = 4,
        num_folds: int = 5,
    ) -> CausalQuantileFit:
        """Fit causal OOF quantile edges strictly on pre-cutoff training frames."""
        return fit_causal_quantile_edges(
            frames=frames,
            feature_name=feature_name,
            cutoff_ts_utc=cutoff_ts_utc,
            num_bins=num_bins,
            num_folds=num_folds,
        )
