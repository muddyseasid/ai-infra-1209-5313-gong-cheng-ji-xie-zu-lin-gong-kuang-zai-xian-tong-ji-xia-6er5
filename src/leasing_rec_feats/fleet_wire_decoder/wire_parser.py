"""Physical unit parsers, full-width normalization, and physical-bound telemetry checks."""

from __future__ import annotations

import math
import re
import unicodedata
from datetime import datetime, timezone

from .contracts import NULL_SENTINELS, DecodedTelemetryFrame, RawTelemetryPacket

_VALUE_UNIT_RE = re.compile(r"^\s*([+-]?\d+(?:[.,]\d+)?)\s*([a-zA-Z%°/\u4e00-\u9fa5]*)\s*$")

_MASS_TO_TONS = {
    "": 1.0,
    "t": 1.0,
    "ton": 1.0,
    "tons": 1.0,
    "吨": 1.0,
    "kg": 0.001,
    "千克": 0.001,
}

_PRESSURE_TO_BAR = {
    "": 1.0,
    "bar": 1.0,
    "mpa": 10.0,
    "kpa": 0.01,
    "psi": 0.06894757,
}

_HOURS_TO_H = {
    "": 1.0,
    "h": 1.0,
    "hr": 1.0,
    "hrs": 1.0,
    "hour": 1.0,
    "hours": 1.0,
    "小时": 1.0,
    "m": 1.0 / 60.0,
    "min": 1.0 / 60.0,
    "mins": 1.0 / 60.0,
}

PHYSICAL_BOUNDS = {
    "tonnage_tons": (0.5, 500.0),
    "engine_hours": (0.0, 250000.0),
    "hydraulic_bar": (10.0, 500.0),
    "fuel_burn_lph": (0.0, 150.0),
    "ambient_temp_c": (-45.0, 65.0),
    "utilization_ratio": (0.0, 1.0),
}


def normalize_numeric_token(raw: str | float | int | None) -> tuple[str, str]:
    """Normalize full-width characters, strip commas, and split numeric literal from unit."""
    if raw is None:
        return "", ""
    if isinstance(raw, (int, float)):
        if math.isnan(float(raw)) or math.isinf(float(raw)):
            return "NAN", ""
        return str(float(raw)), ""
    text = unicodedata.normalize("NFKC", str(raw)).strip()
    upper = text.upper()
    if upper in NULL_SENTINELS:
        return "", ""
    cleaned = text.replace(",", "")
    match = _VALUE_UNIT_RE.match(cleaned)
    if not match:
        return "INVALID", cleaned
    return match.group(1), match.group(2).lower()


def parse_converted_signal(
    raw: str | float | int | None,
    unit_table: dict[str, float],
    field_name: str,
) -> tuple[float | None, str | None]:
    """Parse a physical measurement with unit conversion and range validation."""
    num_str, unit = normalize_numeric_token(raw)
    if not num_str:
        return None, f"MISSING_{field_name.upper()}"
    if num_str in {"NAN", "INVALID"}:
        return None, f"MALFORMED_{field_name.upper()}"
    if unit not in unit_table:
        return None, f"UNKNOWN_UNIT_{field_name.upper()}"
    try:
        val = float(num_str) * unit_table[unit]
    except ValueError:
        return None, f"MALFORMED_{field_name.upper()}"
    if math.isnan(val) or math.isinf(val):
        return None, f"NONFINITE_{field_name.upper()}"
    lo, hi = PHYSICAL_BOUNDS[field_name]
    if val < lo or val > hi:
        return None, f"OUT_OF_RANGE_{field_name.upper()}"
    return round(val, 6), None


def normalize_utc_timestamp(ts_raw: str) -> tuple[str, str | None]:
    """Parse ISO-8601 timestamp with timezone offset and normalize to UTC Z string."""
    text = str(ts_raw or "").strip()
    if not text:
        return "1970-01-01T00:00:00Z", "MISSING_EVENT_TS"
    iso_candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(iso_candidate)
    except ValueError:
        return "1970-01-01T00:00:00Z", "MALFORMED_EVENT_TS"
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ"), None


def decode_packet(packet: RawTelemetryPacket) -> DecodedTelemetryFrame:
    """Decode one raw telemetry packet into a normalized physical-unit frame."""
    reasons: list[str] = []

    tonnage, r_ton = parse_converted_signal(packet.tonnage_raw, _MASS_TO_TONS, "tonnage_tons")
    if r_ton:
        reasons.append(r_ton)
    eng_hrs, r_hrs = parse_converted_signal(packet.engine_hours_raw, _HOURS_TO_H, "engine_hours")
    if r_hrs:
        reasons.append(r_hrs)
    hyd_bar, r_hyd = parse_converted_signal(packet.hydraulic_pressure_raw, _PRESSURE_TO_BAR, "hydraulic_bar")
    if r_hyd:
        reasons.append(r_hyd)
    fuel, r_fuel = parse_converted_signal(packet.fuel_burn_lph, {"": 1.0, "lph": 1.0, "l/h": 1.0}, "fuel_burn_lph")
    if r_fuel:
        reasons.append(r_fuel)
    temp, r_temp = parse_converted_signal(packet.ambient_temp_c, {"": 1.0, "c": 1.0, "°c": 1.0}, "ambient_temp_c")
    if r_temp:
        reasons.append(r_temp)
    util, r_util = parse_converted_signal(packet.utilization_ratio, {"": 1.0, "%": 0.01}, "utilization_ratio")
    if r_util:
        reasons.append(r_util)

    utc_ts, r_ts = normalize_utc_timestamp(packet.event_ts)
    if r_ts:
        reasons.append(r_ts)

    signals = (tonnage, eng_hrs, hyd_bar, fuel, temp, util)
    valid_signals = sum(1 for item in signals if item is not None)
    if not packet.frame_id or not packet.rig_id:
        reasons.append("MISSING_IDENTITY_KEY")

    return DecodedTelemetryFrame(
        frame_id=packet.frame_id or "UNKNOWN_FRAME",
        rig_id=packet.rig_id or "UNKNOWN_RIG",
        region=packet.region or "unknown",
        rig_category=packet.rig_category or "unknown",
        tonnage_tons=tonnage,
        engine_hours=eng_hrs,
        hydraulic_bar=hyd_bar,
        fuel_burn_lph=fuel,
        ambient_temp_c=temp,
        utilization_ratio=util,
        event_ts_utc=utc_ts,
        split_tag=packet.split_tag if packet.split_tag in {"train", "eval", "holdout"} else "eval",
        valid_signals=valid_signals,
        reason_codes=tuple(sorted(set(reasons))),
    )
