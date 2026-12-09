"""Contracts for config-digest feature cache and stage DAG validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class FeatureStageEdge:
    """Directed dependency edge in the feature computation DAG."""

    upstream: str
    downstream: str


@dataclass(frozen=True)
class RecommendedFeatureFrame:
    """Final assembled recommendation feature frame ready for ranking & lineage storage."""

    frame_id: str
    rig_id: str
    schema_id: str
    config_digest: str
    region: str
    rig_category: str
    tonnage_band: str
    bucket_indices: dict[str, int]
    bucket_weights: dict[str, tuple[float, ...]]
    utilization_final: float
    hydraulic_bar_final: float
    prior_rent_cny: float
    trust_confidence: float
    fallback_used: bool
    fallback_tier: str
    reason_codes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize frame into deterministic JSON-compatible dictionary."""
        return {
            "frame_id": self.frame_id,
            "rig_id": self.rig_id,
            "schema_id": self.schema_id,
            "config_digest": self.config_digest,
            "region": self.region,
            "rig_category": self.rig_category,
            "tonnage_band": self.tonnage_band,
            "bucket_indices": self.bucket_indices,
            "bucket_weights": {k: list(v) for k, v in self.bucket_weights.items()},
            "utilization_final": self.utilization_final,
            "hydraulic_bar_final": self.hydraulic_bar_final,
            "prior_rent_cny": self.prior_rent_cny,
            "trust_confidence": self.trust_confidence,
            "fallback_used": self.fallback_used,
            "fallback_tier": self.fallback_tier,
            "reason_codes": list(self.reason_codes),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RecommendedFeatureFrame:
        """Reconstruct a RecommendedFeatureFrame from cached JSON dictionary."""
        return cls(
            frame_id=str(payload["frame_id"]),
            rig_id=str(payload["rig_id"]),
            schema_id=str(payload["schema_id"]),
            config_digest=str(payload["config_digest"]),
            region=str(payload["region"]),
            rig_category=str(payload["rig_category"]),
            tonnage_band=str(payload["tonnage_band"]),
            bucket_indices={str(k): int(v) for k, v in payload["bucket_indices"].items()},
            bucket_weights={str(k): tuple(float(x) for x in v) for k, v in payload["bucket_weights"].items()},
            utilization_final=float(payload["utilization_final"]),
            hydraulic_bar_final=float(payload["hydraulic_bar_final"]),
            prior_rent_cny=float(payload["prior_rent_cny"]),
            trust_confidence=float(payload["trust_confidence"]),
            fallback_used=bool(payload["fallback_used"]),
            fallback_tier=str(payload["fallback_tier"]),
            reason_codes=tuple(str(r) for r in payload.get("reason_codes", ())),
        )


@dataclass(frozen=True)
class CacheLookupResult:
    """Outcome of querying the digest-bound feature frame cache."""

    hit: bool
    cache_key: str
    config_digest: str
    frame: RecommendedFeatureFrame | None
    status_code: str
