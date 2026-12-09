"""Hierarchical regional prior fitting (OOF + causal cutoff) and cold-start backfill logic."""

from __future__ import annotations

import hashlib
from typing import Any, Sequence

from leasing_rec_feats.fleet_wire_decoder.contracts import DecodedTelemetryFrame
from leasing_rec_feats.telemetry_drift_gate.contracts import TelemetryGateDecision

from .contracts import BackfilledFeatureFrame, RegionPriorRecord

DEFAULT_CATEGORY_PRIORS = {
    "excavator": {"utilization": 0.72, "rent_cny": 1950.0, "hydraulic_bar": 250.0},
    "crane": {"utilization": 0.69, "rent_cny": 2650.0, "hydraulic_bar": 255.0},
    "loader": {"utilization": 0.66, "rent_cny": 1480.0, "hydraulic_bar": 225.0},
    "bulldozer": {"utilization": 0.64, "rent_cny": 2100.0, "hydraulic_bar": 235.0},
    "aerial_lift": {"utilization": 0.75, "rent_cny": 980.0, "hydraulic_bar": 190.0},
    "unknown": {"utilization": 0.62, "rent_cny": 1750.0, "hydraulic_bar": 230.0},
}


def classify_tonnage_band(tonnage_tons: float | None) -> str:
    """Map continuous equipment tonnage into discrete operational weight class."""
    if tonnage_tons is None:
        return "band_unknown"
    if tonnage_tons < 12.0:
        return "light_lt12t"
    if tonnage_tons < 30.0:
        return "medium_12_30t"
    return "heavy_ge30t"


def _fold_id(rig_id: str, num_folds: int) -> int:
    digest = hashlib.md5(rig_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % max(1, num_folds)


def fit_oof_regional_priors(
    frames: Sequence[DecodedTelemetryFrame],
    region_defaults: dict[str, dict[str, Any]],
    *,
    cutoff_ts_utc: str,
    smoothing_alpha: float = 12.0,
    num_folds: int = 5,
) -> dict[str, RegionPriorRecord]:
    """Fit Bayesian-smoothed regional priors strictly on pre-cutoff train samples (OOF safe)."""
    causal_train = [
        f
        for f in frames
        if f.split_tag == "train" and f.event_ts_utc < cutoff_ts_utc and f.utilization_ratio is not None
    ]

    global_util = 0.68
    if causal_train:
        global_util = sum(float(f.utilization_ratio or 0.0) for f in causal_train) / len(causal_train)

    grouped: dict[tuple[str, str, str], list[DecodedTelemetryFrame]] = {}
    for frame in causal_train:
        band = classify_tonnage_band(frame.tonnage_tons)
        grouped.setdefault((frame.region, frame.rig_category, band), []).append(frame)

    records: dict[str, RegionPriorRecord] = {}

    for region_name, cfg in sorted(region_defaults.items()):
        r_util = float(cfg.get("base_utilization", global_util))
        r_rent = float(cfg.get("avg_daily_rent_cny", 1800.0))
        key = f"{region_name}|*|*"
        records[key] = RegionPriorRecord(
            prior_key=key,
            region=region_name,
            rig_category="*",
            tonnage_band="*",
            prior_utilization=round(r_util, 6),
            prior_rent_cny=round(r_rent, 2),
            sample_count=0,
            cutoff_ts=cutoff_ts_utc,
        )

    for cat_name, defaults in sorted(DEFAULT_CATEGORY_PRIORS.items()):
        key = f"*|{cat_name}|*"
        records[key] = RegionPriorRecord(
            prior_key=key,
            region="*",
            rig_category=cat_name,
            tonnage_band="*",
            prior_utilization=defaults["utilization"],
            prior_rent_cny=defaults["rent_cny"],
            sample_count=0,
            cutoff_ts=cutoff_ts_utc,
        )

    for (region, cat, band), members in sorted(grouped.items()):
        reg_cfg = region_defaults.get(region, {})
        cat_cfg = DEFAULT_CATEGORY_PRIORS.get(cat, DEFAULT_CATEGORY_PRIORS["unknown"])
        prior_base_util = float(reg_cfg.get("base_utilization", cat_cfg["utilization"]))
        prior_rent = float(reg_cfg.get("avg_daily_rent_cny", cat_cfg["rent_cny"]))

        # Out-of-fold leave-one-fold-out mean estimate averaged across populated folds
        fold_estimates: list[float] = []
        for f_idx in range(max(1, num_folds)):
            oof_vals = [
                float(m.utilization_ratio or 0.0)
                for m in members
                if _fold_id(m.rig_id, num_folds) != f_idx
            ]
            if oof_vals:
                n = len(oof_vals)
                smoothed = (sum(oof_vals) + smoothing_alpha * prior_base_util) / (n + smoothing_alpha)
                fold_estimates.append(smoothed)
        if fold_estimates:
            final_util = sum(fold_estimates) / len(fold_estimates)
        else:
            vals = [float(m.utilization_ratio or 0.0) for m in members]
            final_util = (sum(vals) + smoothing_alpha * prior_base_util) / (len(vals) + smoothing_alpha)

        key = f"{region}|{cat}|{band}"
        records[key] = RegionPriorRecord(
            prior_key=key,
            region=region,
            rig_category=cat,
            tonnage_band=band,
            prior_utilization=round(final_util, 6),
            prior_rent_cny=round(prior_rent, 2),
            sample_count=len(members),
            cutoff_ts=cutoff_ts_utc,
        )

    records["*|*|*"] = RegionPriorRecord(
        prior_key="*|*|*",
        region="*",
        rig_category="*",
        tonnage_band="*",
        prior_utilization=round(global_util, 6),
        prior_rent_cny=1800.0,
        sample_count=len(causal_train),
        cutoff_ts=cutoff_ts_utc,
    )
    return records


def resolve_prior_hierarchy(
    priors: dict[str, RegionPriorRecord],
    region: str,
    rig_category: str,
    tonnage_band: str,
) -> tuple[RegionPriorRecord, str]:
    """Resolve most specific regional/category cold-start prior along deterministic hierarchy."""
    candidates = [
        (f"{region}|{rig_category}|{tonnage_band}", "TIER_1_REGION_CAT_BAND"),
        (f"{region}|{rig_category}|*", "TIER_2_REGION_CAT"),
        (f"{region}|*|*", "TIER_3_REGION_BASELINE"),
        (f"*|{rig_category}|*", "TIER_4_CATEGORY_BASELINE"),
        ("*|*|*", "TIER_5_GLOBAL_BASELINE"),
    ]
    for key, tier in candidates:
        if key in priors:
            return priors[key], tier
    return (
        RegionPriorRecord(
            prior_key="*|*|*",
            region="*",
            rig_category="*",
            tonnage_band="*",
            prior_utilization=0.65,
            prior_rent_cny=1800.0,
            sample_count=0,
            cutoff_ts="1970-01-01T00:00:00Z",
        ),
        "TIER_5_GLOBAL_BASELINE",
    )


def apply_prior_backfill(
    frame: DecodedTelemetryFrame,
    gate: TelemetryGateDecision,
    priors: dict[str, RegionPriorRecord],
    region_defaults: dict[str, dict[str, Any]],
) -> BackfilledFeatureFrame:
    """Backfill degraded or OOD telemetry frame using hierarchical regional baseline priors."""
    band = classify_tonnage_band(frame.tonnage_tons)
    prior_rec, tier = resolve_prior_hierarchy(priors, frame.region, frame.rig_category, band)
    cat_defaults = DEFAULT_CATEGORY_PRIORS.get(frame.rig_category, DEFAULT_CATEGORY_PRIORS["unknown"])
    reg_cfg = region_defaults.get(frame.region, {})
    nominal_bar = float(reg_cfg.get("hydraulic_bar_nominal", cat_defaults["hydraulic_bar"]))

    reasons = list(gate.reason_codes)
    if gate.ood_rejected or frame.utilization_ratio is None:
        util_final = prior_rec.prior_utilization
        fallback_used = True
        reasons.append(f"BACKFILL_{tier}")
    elif gate.needs_prior_fallback:
        alpha = max(0.0, min(1.0, gate.trust_confidence))
        util_final = alpha * float(frame.utilization_ratio) + (1.0 - alpha) * prior_rec.prior_utilization
        fallback_used = True
        reasons.append(f"BLENDED_{tier}")
    else:
        util_final = float(frame.utilization_ratio)
        fallback_used = False

    if gate.ood_rejected or frame.hydraulic_bar is None:
        hyd_final = nominal_bar
        fallback_used = True
    else:
        hyd_final = float(frame.hydraulic_bar)

    return BackfilledFeatureFrame(
        frame_id=frame.frame_id,
        rig_id=frame.rig_id,
        region=frame.region,
        rig_category=frame.rig_category,
        tonnage_band=band,
        utilization_final=round(util_final, 6),
        hydraulic_bar_final=round(hyd_final, 6),
        prior_rent_cny=prior_rec.prior_rent_cny,
        fallback_used=fallback_used,
        fallback_tier=tier if fallback_used else "DIRECT_TELEMETRY",
        trust_confidence=gate.trust_confidence,
        reason_codes=tuple(sorted(set(reasons))),
    )
