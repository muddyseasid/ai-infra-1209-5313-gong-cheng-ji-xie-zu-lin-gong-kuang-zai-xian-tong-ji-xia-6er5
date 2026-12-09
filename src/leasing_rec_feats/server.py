"""Standard-library ThreadingHTTPServer JSON API for leasing_rec_feats."""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from leasing_rec_feats.cli import load_policy, load_sample_json
from leasing_rec_feats.core import OptimisticConflictError
from leasing_rec_feats.lease_lineage_store import LeaseLineageStoreService


RouteHandler = Callable[[dict[str, Any], dict[str, list[str]]], tuple[int, dict[str, Any]]]


class LeasingServerContext:
    """Holds shared engine instance and route manifest for HTTP request dispatch."""

    def __init__(self, engine: LeaseLineageStoreService) -> None:
        self.engine = engine
        self.routes: list[tuple[str, str, str]] = [
            ("GET", r"^/healthz$", "handle_healthz"),
            ("GET", r"^/routes$", "handle_routes"),
            ("GET", r"^/api/schemas$", "handle_list_schemas"),
            ("POST", r"^/api/schemas/register$", "handle_register_schema"),
            ("POST", r"^/api/schemas/promote$", "handle_promote_schema"),
            ("POST", r"^/api/decode$", "handle_decode"),
            ("POST", r"^/api/features/build$", "handle_build_features"),
            ("POST", r"^/api/drift/check$", "handle_drift_check"),
            ("GET", r"^/api/lineage$", "handle_list_lineage"),
            ("POST", r"^/api/audit/invariance$", "handle_audit_invariance"),
        ]

    def handle_healthz(self, _body: dict[str, Any], _qs: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        active = self.engine.schemas.get_active_schema("all_machinery")
        return HTTPStatus.OK, {
            "status": "ok",
            "service": "leasing_rec_feats",
            "active_schema_id": active.schema_id if active else None,
        }

    def handle_routes(self, _body: dict[str, Any], _qs: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        return HTTPStatus.OK, {
            "routes": [{"method": m, "pattern": p, "handler": h} for m, p, h in self.routes]
        }

    def handle_list_schemas(self, _body: dict[str, Any], qs: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        scope = qs.get("category_scope", [None])[0]
        items = [s.to_dict() for s in self.engine.schemas.list_schemas(scope)]
        overlaps = self.engine.schemas.check_overlaps(scope)
        return HTTPStatus.OK, {
            "schemas": items,
            "overlaps": [
                {
                    "left_schema_id": o.left_schema_id,
                    "right_schema_id": o.right_schema_id,
                    "overlap_start": o.overlap_start,
                    "overlap_end": o.overlap_end,
                    "reason_code": o.reason_code,
                }
                for o in overlaps
            ],
        }

    def handle_register_schema(self, body: dict[str, Any], _qs: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        created = self.engine.schemas.register_schema(
            schema_id=str(body["schema_id"]),
            category_scope=str(body.get("category_scope", "all_machinery")),
            version_num=int(body["version_num"]),
            status=str(body.get("status", "DRAFT")),
            effective_from=str(body["effective_from"]),
            effective_to=str(body["effective_to"]),
            bins=body["bins"],
            baseline_stats=body["baseline_stats"],
            expected_lock_version=body.get("expected_lock_version"),
        )
        return HTTPStatus.CREATED, {"schema": created.to_dict()}

    def handle_promote_schema(self, body: dict[str, Any], _qs: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        result = self.engine.upgrade_schema_and_propagate(
            schema_id=str(body["schema_id"]),
            expected_lock_version=int(body["expected_lock_version"]),
            cutoff_ts_utc=str(body.get("cutoff_ts_utc", "2026-12-05T08:00:00Z")),
            training_payloads=body.get("training_payloads"),
        )
        return HTTPStatus.OK, result

    def handle_decode(self, body: dict[str, Any], _qs: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        batch_id = str(body.get("batch_id", "http-decode"))
        frames = body.get("frames", [])
        decoded = self.engine.decoder.decode_batch(batch_id, frames)
        return HTTPStatus.OK, {
            "batch_id": decoded.batch_id,
            "clean_count": decoded.clean_count,
            "degraded_count": decoded.degraded_count,
            "reason_histogram": decoded.reason_histogram,
            "frames": [
                {
                    "frame_id": f.frame_id,
                    "rig_id": f.rig_id,
                    "tonnage_tons": f.tonnage_tons,
                    "engine_hours": f.engine_hours,
                    "hydraulic_bar": f.hydraulic_bar,
                    "utilization_ratio": f.utilization_ratio,
                    "reason_codes": list(f.reason_codes),
                }
                for f in decoded.frames
            ],
        }

    def handle_build_features(self, body: dict[str, Any], _qs: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        framing_policy = None
        if body.get("framing"):
            from leasing_rec_feats.lease_lineage_store.framing_planner import FramingPolicy as FP

            cfg = body["framing"]
            framing_policy = FP(
                max_frames=int(cfg.get("max_frames", self.engine.framing_policy.max_frames)),
                max_bytes=int(cfg.get("max_bytes", self.engine.framing_policy.max_bytes)),
                max_head_wait_ms=int(
                    cfg.get("max_head_wait_ms", self.engine.framing_policy.max_head_wait_ms)
                ),
            )
        out = self.engine.build_feature_frames(
            batch_id=str(body.get("batch_id", "http-batch")),
            raw_frames=body.get("frames", []),
            cutoff_ts_utc=str(body.get("cutoff_ts_utc", "2026-12-05T08:00:00Z")),
            target_schema_id=body.get("target_schema_id"),
            source_schema_id=body.get("source_schema_id"),
            persist_lineage=bool(body.get("persist_lineage", True)),
            framing_policy=framing_policy,
            effective_at_ts=bool(body.get("effective_at_ts", False)),
        )
        return HTTPStatus.OK, {
            "batch_id": out.batch_id,
            "active_schema_id": out.active_schema_id,
            "config_digest": out.config_digest,
            "cache_hits": out.cache_hits,
            "cache_misses": out.cache_misses,
            "fallback_count": out.fallback_count,
            "sub_batch_count": out.sub_batch_count,
            "sub_batch_plan": list(out.sub_batch_plan),
            "resolved_versions": list(out.resolved_versions),
            "drift_summary": out.drift_summary,
            "frames": list(out.frames),
        }

    def handle_drift_check(self, body: dict[str, Any], _qs: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        out = self.engine.build_feature_frames(
            batch_id=str(body.get("batch_id", "http-drift")),
            raw_frames=body.get("frames", []),
            cutoff_ts_utc=str(body.get("cutoff_ts_utc", "2026-12-05T08:00:00Z")),
            target_schema_id=body.get("target_schema_id"),
            persist_lineage=False,
        )
        return HTTPStatus.OK, {
            "batch_id": out.batch_id,
            "active_schema_id": out.active_schema_id,
            "drift_summary": out.drift_summary,
        }

    def handle_list_lineage(self, _body: dict[str, Any], qs: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        batch_id = qs.get("batch_id", [None])[0]
        limit = int(qs.get("limit", ["50"])[0])
        rows = self.engine.list_lineage(batch_id=batch_id, limit=limit)
        return HTTPStatus.OK, {
            "count": len(rows),
            "entries": [
                {
                    "lineage_id": r.lineage_id,
                    "batch_id": r.batch_id,
                    "frame_id": r.frame_id,
                    "schema_id": r.schema_id,
                    "config_digest": r.config_digest,
                    "schema_lock_version": r.schema_lock_version,
                    "effective_from": r.effective_from,
                    "effective_to": r.effective_to,
                    "fallback_used": r.fallback_used,
                    "reason_codes": list(r.reason_codes),
                    "wal_seq": r.wal_seq,
                }
                for r in rows
            ],
        }

    def handle_audit_invariance(self, body: dict[str, Any], _qs: dict[str, list[str]]) -> tuple[int, dict[str, Any]]:
        inv = self.engine.verify_batch_invariance(
            batch_id=str(body.get("batch_id", "http-inv")),
            raw_frames=body.get("frames", []),
            cutoff_ts_utc=str(body.get("cutoff_ts_utc", "2026-12-05T08:00:00Z")),
        )
        return HTTPStatus.OK, {
            "batch_id": inv.batch_id,
            "frame_count": inv.frame_count,
            "max_bucket_weight_diff": inv.max_bucket_weight_diff,
            "max_scalar_diff": inv.max_scalar_diff,
            "reason_mismatch_count": inv.reason_mismatch_count,
            "invariant_passed": inv.invariant_passed,
        }


def make_handler_class(ctx: LeasingServerContext) -> type[BaseHTTPRequestHandler]:
    """Bind LeasingServerContext to a BaseHTTPRequestHandler subclass."""

    class LeasingHttpHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _dispatch(self, method: str) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            body: dict[str, Any] = {}
            if method == "POST":
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length > 0:
                    raw = self.rfile.read(length).decode("utf-8")
                    body = json.loads(raw)

            for route_method, pattern, attr in ctx.routes:
                if route_method == method and re.match(pattern, parsed.path):
                    handler_fn: RouteHandler = getattr(ctx, attr)
                    try:
                        status, payload = handler_fn(body, qs)
                        self._send_json(status, payload)
                    except OptimisticConflictError as exc:
                        self._send_json(HTTPStatus.CONFLICT, {"error": str(exc), "code": "STALE_SCHEMA_CONFLICT"})
                    except (ValueError, KeyError) as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Route not found: {method} {parsed.path}"})

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

    return LeasingHttpHandler


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 18413,
    *,
    db_path: str | None = None,
    seed_defaults: bool = True,
) -> tuple[ThreadingHTTPServer, LeasingServerContext]:
    """Create configured ThreadingHTTPServer bound to host:port."""
    resolved_db = db_path or os.environ.get("LEASING_DB_PATH")
    if not resolved_db:
        resolved_db = str(Path(tempfile.gettempdir()) / "leasing_rec_feats_srv.db")
    engine = LeaseLineageStoreService(resolved_db, load_policy())
    if seed_defaults:
        rollout = load_sample_json("schema_rollout.json")
        engine.bootstrap_schemas(rollout["schemas"])
    ctx = LeasingServerContext(engine)
    server = ThreadingHTTPServer((host, port), make_handler_class(ctx))
    return server, ctx


def main(argv: list[str] | None = None) -> int:
    """Run ThreadingHTTPServer until interrupted."""
    parser = argparse.ArgumentParser(description="leasing_rec_feats HTTP server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18413)
    parser.add_argument("--db-path", default=None)
    args = parser.parse_args(argv)
    server, _ = create_http_server(args.host, args.port, db_path=args.db_path)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
