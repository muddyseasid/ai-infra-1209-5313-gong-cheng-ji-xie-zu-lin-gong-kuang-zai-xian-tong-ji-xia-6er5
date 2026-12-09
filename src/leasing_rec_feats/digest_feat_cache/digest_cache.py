"""Config-digest bound cache keys, topological DAG cycle checks, and stale entry eviction."""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from typing import Any, Sequence

from .contracts import FeatureStageEdge


def validate_feature_stage_dag(edges: Sequence[FeatureStageEdge]) -> tuple[str, ...]:
    """Perform Kahn topological sort and reject cyclic feature stage pipelines."""
    nodes: set[str] = set()
    adj: dict[str, set[str]] = {}
    indegree: dict[str, int] = {}

    for edge in edges:
        nodes.add(edge.upstream)
        nodes.add(edge.downstream)
        adj.setdefault(edge.upstream, set())
        indegree.setdefault(edge.upstream, 0)
        indegree.setdefault(edge.downstream, 0)
        if edge.downstream not in adj[edge.upstream]:
            adj[edge.upstream].add(edge.downstream)
            indegree[edge.downstream] += 1

    queue = sorted(n for n, deg in indegree.items() if deg == 0)
    order: list[str] = []
    while queue:
        cur = queue.pop(0)
        order.append(cur)
        for nxt in sorted(adj.get(cur, ())):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
                queue.sort()

    if len(order) != len(nodes):
        cyclic = sorted(n for n in nodes if n not in order)
        raise ValueError(f"FEATURE_DAG_CYCLE_DETECTED: nodes={','.join(cyclic)}")
    return tuple(order)


def compute_config_digest(
    *,
    code_version: str,
    schema_id: str,
    schema_digest: str,
    policy_payload: dict[str, Any],
    region_bank_epoch: str,
) -> str:
    """Compute SHA-256 cache validity fingerprint over code, schema, policy, and priors."""
    blob = json.dumps(
        {
            "code_version": code_version,
            "schema_id": schema_id,
            "schema_digest": schema_digest,
            "policy": policy_payload,
            "region_bank_epoch": region_bank_epoch,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def build_cache_key(frame_id: str, rig_id: str, config_digest: str, raw_signature: str) -> str:
    """Build deterministic cache key binding frame identity, raw telemetry, and config_digest."""
    material = f"{frame_id}|{rig_id}|{config_digest}|{raw_signature}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()[:32]


class BoundedDigestCache:
    """In-memory LRU layer synchronized with WAL digest invalidation."""

    def __init__(self, max_entries: int = 2048) -> None:
        self._max_entries = max(16, max_entries)
        self._store: OrderedDict[str, tuple[str, dict[str, Any]]] = OrderedDict()
        # The ThreadingHTTPServer shares one cache across request threads; guard every mutation.
        self._lock = threading.RLock()

    def get(self, cache_key: str, expected_digest: str) -> dict[str, Any] | None:
        """Retrieve entry only if its stored config_digest matches expected_digest."""
        with self._lock:
            item = self._store.get(cache_key)
            if item is None:
                return None
            stored_digest, payload = item
            if stored_digest != expected_digest:
                del self._store[cache_key]
                return None
            self._store.move_to_end(cache_key)
            return payload

    def put(self, cache_key: str, config_digest: str, payload: dict[str, Any]) -> None:
        """Store entry bound to config_digest and evict oldest if over capacity."""
        with self._lock:
            self._store[cache_key] = (config_digest, payload)
            self._store.move_to_end(cache_key)
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)

    def invalidate_except(self, active_digest: str) -> int:
        """Purge all in-memory entries whose config_digest != active_digest."""
        with self._lock:
            stale = [k for k, (d, _) in self._store.items() if d != active_digest]
            for k in stale:
                del self._store[k]
            return len(stale)
