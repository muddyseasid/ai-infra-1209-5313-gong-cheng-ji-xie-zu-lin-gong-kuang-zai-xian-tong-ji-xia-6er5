"""Public service facade for decoding jobsite machinery telemetry streams."""

from __future__ import annotations

from typing import Any

from .contracts import DecodedTelemetryFrame, RawTelemetryPacket, WireDecodeBatch
from .wire_parser import decode_packet


class FleetWireDecoderService:
    """Decodes single or batched equipment telemetry frames with reason attribution."""

    def decode_one(self, payload: dict[str, Any] | RawTelemetryPacket) -> DecodedTelemetryFrame:
        """Decode one raw dictionary or RawTelemetryPacket into a DecodedTelemetryFrame."""
        packet = payload if isinstance(payload, RawTelemetryPacket) else RawTelemetryPacket.from_dict(payload)
        return decode_packet(packet)

    def decode_batch(self, batch_id: str, payloads: list[dict[str, Any] | RawTelemetryPacket]) -> WireDecodeBatch:
        """Decode a batch of raw telemetry frames and summarize reason codes."""
        decoded: list[DecodedTelemetryFrame] = []
        histogram: dict[str, int] = {}
        clean_count = 0
        degraded_count = 0

        for item in payloads:
            frame = self.decode_one(item)
            decoded.append(frame)
            if frame.is_degraded:
                degraded_count += 1
                for code in frame.reason_codes:
                    histogram[code] = histogram.get(code, 0) + 1
            else:
                clean_count += 1

        return WireDecodeBatch(
            batch_id=batch_id,
            frames=tuple(decoded),
            clean_count=clean_count,
            degraded_count=degraded_count,
            reason_histogram=dict(sorted(histogram.items())),
        )
