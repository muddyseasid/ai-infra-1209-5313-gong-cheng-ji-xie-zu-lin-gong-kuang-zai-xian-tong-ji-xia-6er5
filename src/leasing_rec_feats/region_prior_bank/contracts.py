"""Contracts for regional machinery cold-start priors and fallback feature frames."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RegionPriorRecord:
    """Smoothed Bayesian regional utilization and daily rent prior."""

    prior_key: str
    region: str
    rig_category: str
    tonnage_band: str
    prior_utilization: float
    prior_rent_cny: float
    sample_count: int
    cutoff_ts: str


@dataclass(frozen=True)
class BackfilledFeatureFrame:
    """Feature frame enriched with regional cold-start priors when OOD or sparse."""

    frame_id: str
    rig_id: str
    region: str
    rig_category: str
    tonnage_band: str
    utilization_final: float
    hydraulic_bar_final: float
    prior_rent_cny: float
    fallback_used: bool
    fallback_tier: str
    trust_confidence: float
    reason_codes: tuple[str, ...] = field(default_factory=tuple)
