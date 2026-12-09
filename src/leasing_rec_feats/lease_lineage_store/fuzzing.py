"""Property-style fuzzing: randomized streams must stay batch=1 invariant under reorder/split.

Pure standard library. Each trial generates a mix of clean, out-of-range, malformed, null, and
OOD telemetry frames, then asserts that independent batch=1 recomputation, every random
permutation, and every random partition produce byte-identical per-frame feature vectors within
the 1e-6 numeric tolerance. A single mismatch fails the whole fuzz run.
"""

from __future__ import annotations

import random
from typing import Any

from leasing_rec_feats.lease_lineage_store import LeaseLineageStoreService

_CATEGORIES = ("excavator", "crane", "loader", "bulldozer", "aerial_lift", "unknown")
_REGIONS = ("east_china", "southwest", "north_china", "south_china", "unknown_zone")
_GOOD_PRESSURE = ("24.8 MPa", "262 bar", "21.5 mpa", "250 bar")
_BAD_PRESSURE = ("980.0 MPa", "-12 bar", "N/A", "garbage-unit xyz")
_GOOD_UTIL = ("0.42", "0.78", "85%", "0.61", "0.9")
_BAD_UTIL = ("1.25", "-0.1", "NULL", "NaN")


def _random_frame(rng: random.Random, idx: int) -> dict[str, Any]:
    mode = rng.random()
    frame: dict[str, Any] = {
        "frame_id": f"FRM-FUZZ-{idx:05d}",
        "rig_id": f"RIG-FUZZ-{rng.randrange(0, 40):03d}",
        "region": rng.choice(_REGIONS),
        "rig_category": rng.choice(_CATEGORIES),
        "tonnage_raw": f"{rng.uniform(5.0, 60.0):.1f} t",
        "engine_hours_raw": f"{rng.uniform(100.0, 120000.0):.1f} h",
        "hydraulic_pressure_raw": rng.choice(_GOOD_PRESSURE),
        "fuel_burn_lph": f"{rng.uniform(1.0, 90.0):.1f}",
        "ambient_temp_c": f"{rng.uniform(-20.0, 45.0):.1f}",
        "utilization_ratio": rng.choice(_GOOD_UTIL),
        "event_ts": f"2026-12-05T0{rng.randrange(0, 12)}:{rng.randrange(0, 60):02d}:00Z",
        "split_tag": rng.choice(("train", "eval", "holdout")),
    }
    if mode < 0.18:
        frame["hydraulic_pressure_raw"] = rng.choice(_BAD_PRESSURE)
    if mode < 0.30:
        frame["utilization_ratio"] = rng.choice(_BAD_UTIL)
    if mode < 0.38:
        frame["engine_hours_raw"] = rng.choice(("NULL", "N/A", ""))
    if mode < 0.44:
        # Extreme but in-range values likely to trip the OOD confidence gate.
        frame["hydraulic_pressure_raw"] = "490 bar"
        frame["ambient_temp_c"] = "60.0"
    return frame


def generate_stream(rng: random.Random, size: int) -> list[dict[str, Any]]:
    """Generate one randomized telemetry stream with degraded/OOD coverage."""
    return [_random_frame(rng, i) for i in range(size)]


def run_fuzz_trials(
    engine: LeaseLineageStoreService,
    *,
    trials: int,
    stream_size: int,
    cutoff_ts_utc: str,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Run randomized invariance trials and aggregate the worst observed deviations."""
    rng = random.Random(seed)
    worst_weight = 0.0
    worst_scalar = 0.0
    failures: list[dict[str, Any]] = []

    for trial in range(trials):
        frames = generate_stream(rng, stream_size)
        perm = list(range(len(frames)))
        rng.shuffle(perm)
        split_sizes = [rng.randrange(1, max(2, len(frames))) for _ in range(3)]
        report = engine.verify_reorder_and_split_invariance(
            batch_id=f"fuzz-{trial}",
            raw_frames=frames,
            cutoff_ts_utc=cutoff_ts_utc,
            permutations=[perm],
            split_sizes=split_sizes,
        )
        worst_weight = max(worst_weight, report["worst_bucket_weight_diff"])
        worst_scalar = max(worst_scalar, report["worst_scalar_diff"])
        if not report["all_invariant"]:
            failures.append({"trial": trial, "report": report})

    return {
        "mode": "fuzz",
        "trials": trials,
        "stream_size": stream_size,
        "seed": seed,
        "all_invariant": not failures,
        "worst_bucket_weight_diff": round(worst_weight, 12),
        "worst_scalar_diff": round(worst_scalar, 12),
        "tolerance": 1e-6,
        "failure_count": len(failures),
        "failures": failures[:5],
    }
