"""Data contracts for jobsite machinery telemetry wire decoding."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


NULL_SENTINELS = frozenset({"", "-", "N/A", "NA", "NULL", "NONE", "UNKNOWN", "NAN", "INF", "-INF"})


@dataclass(frozen=True)
class RawTelemetryPacket:
    """Incoming raw wire payload from a jobsite telemetry gateway."""

    frame_id: str
    rig_id: str
    region: str
    rig_category: str
    tonnage_raw: str | float | int | None
    engine_hours_raw: str | float | int | None
    hydraulic_pressure_raw: str | float | int | None
    fuel_burn_lph: str | float | int | None
    ambient_temp_c: str | float | int | None
    utilization_ratio: str | float | int | None
    event_ts: str
    split_tag: str = "eval"

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RawTelemetryPacket:
        """Build a raw packet from JSON dictionary input."""
        return cls(
            frame_id=str(payload.get("frame_id", "")).strip(),
            rig_id=str(payload.get("rig_id", "")).strip(),
            region=str(payload.get("region", "unknown")).strip().lower(),
            rig_category=str(payload.get("rig_category", "unknown")).strip().lower(),
            tonnage_raw=payload.get("tonnage_raw"),
            engine_hours_raw=payload.get("engine_hours_raw"),
            hydraulic_pressure_raw=payload.get("hydraulic_pressure_raw"),
            fuel_burn_lph=payload.get("fuel_burn_lph"),
            ambient_temp_c=payload.get("ambient_temp_c"),
            utilization_ratio=payload.get("utilization_ratio"),
            event_ts=str(payload.get("event_ts", "")).strip(),
            split_tag=str(payload.get("split_tag", "eval")).strip().lower(),
        )


@dataclass(frozen=True)
class DecodedTelemetryFrame:
    """Normalized physical-unit telemetry frame ready for feature binning."""

    frame_id: str
    rig_id: str
    region: str
    rig_category: str
    tonnage_tons: float | None
    engine_hours: float | None
    hydraulic_bar: float | None
    fuel_burn_lph: float | None
    ambient_temp_c: float | None
    utilization_ratio: float | None
    event_ts_utc: str
    split_tag: str
    valid_signals: int
    reason_codes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_degraded(self) -> bool:
        """Return True if any signal failed validation or unit parsing."""
        return len(self.reason_codes) > 0


@dataclass(frozen=True)
class WireDecodeBatch:
    """Batch decoding output with summary counts and diagnostics."""

    batch_id: str
    frames: tuple[DecodedTelemetryFrame, ...]
    clean_count: int
    degraded_count: int
    reason_histogram: dict[str, int]
