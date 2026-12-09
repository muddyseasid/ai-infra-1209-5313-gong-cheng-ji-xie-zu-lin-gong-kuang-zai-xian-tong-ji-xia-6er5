"""Telemetry Welford variance, PSI/KS drift checks, and OOD confidence gating subpackage."""

from .contracts import FeatureDriftMetrics, TelemetryGateDecision, WelfordRunningStats
from .service import TelemetryDriftGateService

__all__ = [
    "FeatureDriftMetrics",
    "TelemetryDriftGateService",
    "TelemetryGateDecision",
    "WelfordRunningStats",
]
