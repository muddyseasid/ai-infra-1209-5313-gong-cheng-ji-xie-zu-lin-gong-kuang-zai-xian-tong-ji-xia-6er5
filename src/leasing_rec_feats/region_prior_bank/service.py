"""Service facade for regional prior bank fitting, WAL persistence, and cold-start fallback."""

from __future__ import annotations

from typing import Any, Sequence

from leasing_rec_feats.core import LeaseWalVault
from leasing_rec_feats.fleet_wire_decoder.contracts import DecodedTelemetryFrame
from leasing_rec_feats.telemetry_drift_gate.contracts import TelemetryGateDecision

from .contracts import BackfilledFeatureFrame, RegionPriorRecord
from .prior_backfill import apply_prior_backfill, fit_oof_regional_priors


class RegionPriorBankService:
    """Manages hierarchical regional cold-start priors with WAL persistence."""

    def __init__(
        self,
        vault: LeaseWalVault,
        region_defaults: dict[str, dict[str, Any]] | None = None,
        *,
        smoothing_alpha: float = 12.0,
        num_folds: int = 5,
    ) -> None:
        self._vault = vault
        self._region_defaults = region_defaults or {}
        self._smoothing_alpha = smoothing_alpha
        self._num_folds = num_folds

    def refresh_priors(
        self,
        frames: Sequence[DecodedTelemetryFrame],
        cutoff_ts_utc: str,
    ) -> dict[str, RegionPriorRecord]:
        """Fit causal OOF regional priors and atomically replace the bank in the WAL.

        This is a training/administration path only. Online frame building never calls it,
        so the priors seen by a request cannot depend on which frames happen to share a batch.
        """
        records = fit_oof_regional_priors(
            frames=frames,
            region_defaults=self._region_defaults,
            cutoff_ts_utc=cutoff_ts_utc,
            smoothing_alpha=self._smoothing_alpha,
            num_folds=self._num_folds,
        )
        self._vault.replace_region_priors_bulk(
            [
                {
                    "prior_key": rec.prior_key,
                    "region": rec.region,
                    "rig_category": rec.rig_category,
                    "tonnage_band": rec.tonnage_band,
                    "prior_utilization": rec.prior_utilization,
                    "prior_rent_cny": rec.prior_rent_cny,
                    "sample_count": rec.sample_count,
                    "cutoff_ts": rec.cutoff_ts,
                }
                for rec in records.values()
            ]
        )
        return records

    def load_priors(self) -> dict[str, RegionPriorRecord]:
        """Load the frozen persisted regional prior bank from LeaseWalVault once per request."""
        rows = self._vault.fetch_region_priors()
        if not rows:
            return fit_oof_regional_priors(
                frames=(),
                region_defaults=self._region_defaults,
                cutoff_ts_utc="1970-01-01T00:00:00Z",
                smoothing_alpha=self._smoothing_alpha,
                num_folds=self._num_folds,
            )
        return {
            str(r["prior_key"]): RegionPriorRecord(
                prior_key=str(r["prior_key"]),
                region=str(r["region"]),
                rig_category=str(r["rig_category"]),
                tonnage_band=str(r["tonnage_band"]),
                prior_utilization=float(r["prior_utilization"]),
                prior_rent_cny=float(r["prior_rent_cny"]),
                sample_count=int(r["sample_count"]),
                cutoff_ts=str(r["cutoff_ts"]),
            )
            for r in rows
        }

    def resolve_fallback(
        self,
        frame: DecodedTelemetryFrame,
        gate: TelemetryGateDecision,
        priors: dict[str, RegionPriorRecord] | None = None,
    ) -> BackfilledFeatureFrame:
        """Apply cold-start regional backfill to one frame independently of peers."""
        bank = priors if priors is not None else self.load_priors()
        return apply_prior_backfill(frame, gate, bank, self._region_defaults)
