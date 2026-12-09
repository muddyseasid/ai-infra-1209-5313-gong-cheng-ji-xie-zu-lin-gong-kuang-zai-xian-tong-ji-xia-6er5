"""Piecewise quantile bucket remapping and causal OOF quantile edge fitting."""

from __future__ import annotations

import hashlib
import math
from typing import Sequence

from leasing_rec_feats.fleet_wire_decoder.contracts import DecodedTelemetryFrame

from .contracts import CausalQuantileFit


def compute_piecewise_overlap_matrix(
    src_edges: Sequence[float],
    dst_edges: Sequence[float],
) -> tuple[tuple[float, ...], ...]:
    """Build row-stochastic overlap matrix mapping source bins to target bins."""
    if len(src_edges) < 2 or len(dst_edges) < 2:
        raise ValueError("INVALID_BIN_EDGES: at least 2 boundaries required")
    n_src = len(src_edges) - 1
    n_dst = len(dst_edges) - 1
    matrix: list[tuple[float, ...]] = []

    dst_min = float(dst_edges[0])
    dst_max = float(dst_edges[-1])

    for i in range(n_src):
        s_lo = float(src_edges[i])
        s_hi = float(src_edges[i + 1])
        width = s_hi - s_lo
        if width <= 0.0:
            raise ValueError(f"ZERO_WIDTH_SOURCE_BIN: index={i} [{s_lo}, {s_hi})")
        row = [0.0] * n_dst

        # Clamp mass below target minimum into first target bin
        if s_lo < dst_min:
            below = min(s_hi, dst_min) - s_lo
            row[0] += max(0.0, below) / width

        # Clamp mass above target maximum into last target bin
        if s_hi > dst_max:
            above = s_hi - max(s_lo, dst_max)
            row[-1] += max(0.0, above) / width

        # Piecewise linear overlap across interior target bins
        for j in range(n_dst):
            d_lo = float(dst_edges[j])
            d_hi = float(dst_edges[j + 1])
            if d_hi <= d_lo:
                raise ValueError(f"ZERO_WIDTH_TARGET_BIN: index={j} [{d_lo}, {d_hi})")
            overlap = min(s_hi, d_hi) - max(s_lo, d_lo)
            if overlap > 0.0:
                row[j] += overlap / width

        total = sum(row)
        if total <= 0.0:
            row[0] = 1.0
        else:
            row = [w / total for w in row]
        matrix.append(tuple(round(w, 12) for w in row))
    return tuple(matrix)


def remap_histogram(
    src_weights: Sequence[float],
    overlap_matrix: tuple[tuple[float, ...], ...],
) -> tuple[float, ...]:
    """Project a source-schema bin histogram onto target-schema bins conserving total mass."""
    if len(src_weights) != len(overlap_matrix):
        raise ValueError("HISTOGRAM_DIM_MISMATCH")
    n_dst = len(overlap_matrix[0])
    out = [0.0] * n_dst
    total_in = sum(max(0.0, float(w)) for w in src_weights)
    if total_in <= 0.0:
        uniform = 1.0 / n_dst
        return tuple([uniform] * n_dst)

    for i, raw_w in enumerate(src_weights):
        w = max(0.0, float(raw_w)) / total_in
        for j, m_ij in enumerate(overlap_matrix[i]):
            out[j] += w * m_ij

    s = sum(out)
    if s > 0.0:
        out = [x / s for x in out]
    return tuple(round(x, 12) for x in out)


def locate_bin_index(value: float, edges: Sequence[float]) -> int:
    """Locate half-open bin index [edges[k], edges[k+1]) with tail clamping."""
    if value <= edges[0]:
        return 0
    n_bins = len(edges) - 1
    if value >= edges[-1]:
        return n_bins - 1
    for idx in range(n_bins):
        if edges[idx] <= value < edges[idx + 1]:
            return idx
    return n_bins - 1


def map_value_with_compat(
    value: float | None,
    dst_edges: Sequence[float],
    overlap_matrix: tuple[tuple[float, ...], ...] | None = None,
    src_edges: Sequence[float] | None = None,
) -> tuple[int, tuple[float, ...], float]:
    """Map one scalar signal into target bin index and soft distribution without batch leakage."""
    n_dst = len(dst_edges) - 1
    if value is None or math.isnan(value) or math.isinf(value):
        uniform = tuple([round(1.0 / n_dst, 12)] * n_dst)
        return 0, uniform, abs(sum(uniform) - 1.0)

    if overlap_matrix is not None and src_edges is not None:
        src_idx = locate_bin_index(value, src_edges)
        one_hot = [0.0] * (len(src_edges) - 1)
        one_hot[src_idx] = 1.0
        dist = remap_histogram(one_hot, overlap_matrix)
        best_idx = max(range(n_dst), key=lambda j: dist[j])
        return best_idx, dist, abs(sum(dist) - 1.0)

    dst_idx = locate_bin_index(value, dst_edges)
    dist_list = [0.0] * n_dst
    dist_list[dst_idx] = 1.0
    dist_tuple = tuple(dist_list)
    return dst_idx, dist_tuple, 0.0


def _deterministic_fold(rig_id: str, num_folds: int) -> int:
    digest = hashlib.sha256(rig_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % max(1, num_folds)


def fit_causal_quantile_edges(
    frames: Sequence[DecodedTelemetryFrame],
    feature_name: str,
    cutoff_ts_utc: str,
    num_bins: int = 4,
    num_folds: int = 5,
) -> CausalQuantileFit:
    """Fit quantile bin edges strictly from pre-cutoff train frames with OOF fold averages."""
    train_values: list[tuple[str, float]] = []
    excluded_future = 0
    excluded_eval = 0

    for frame in frames:
        if frame.event_ts_utc >= cutoff_ts_utc:
            excluded_future += 1
            continue
        if frame.split_tag != "train":
            excluded_eval += 1
            continue
        val = getattr(frame, feature_name, None)
        if val is not None and not math.isnan(float(val)) and not math.isinf(float(val)):
            train_values.append((frame.rig_id, float(val)))

    if len(train_values) < 2:
        raise ValueError(f"INSUFFICIENT_CAUSAL_TRAIN_SAMPLES: {feature_name} count={len(train_values)}")

    sorted_vals = sorted(v for _, v in train_values)
    edges = [sorted_vals[0]]
    for b in range(1, num_bins):
        pos = (len(sorted_vals) - 1) * (b / num_bins)
        lo = int(math.floor(pos))
        hi = min(len(sorted_vals) - 1, lo + 1)
        frac = pos - lo
        q_val = sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac
        if q_val <= edges[-1]:
            q_val = edges[-1] + 1e-4
        edges.append(round(q_val, 6))
    top_edge = sorted_vals[-1] if sorted_vals[-1] > edges[-1] else edges[-1] + 1e-4
    edges.append(round(top_edge, 6))

    fold_means: list[float] = []
    for fold in range(max(1, num_folds)):
        in_fold = [v for rig_id, v in train_values if _deterministic_fold(rig_id, num_folds) != fold]
        if in_fold:
            fold_means.append(round(sum(in_fold) / len(in_fold), 6))
        else:
            fold_means.append(round(sum(sorted_vals) / len(sorted_vals), 6))

    return CausalQuantileFit(
        feature_name=feature_name,
        cutoff_ts_utc=cutoff_ts_utc,
        train_sample_count=len(train_values),
        excluded_future_count=excluded_future,
        excluded_eval_count=excluded_eval,
        edges=tuple(edges),
        oof_fold_means=tuple(fold_means),
    )
