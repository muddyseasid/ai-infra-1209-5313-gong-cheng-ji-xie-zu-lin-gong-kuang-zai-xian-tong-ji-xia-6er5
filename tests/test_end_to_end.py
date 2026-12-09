"""End-to-end CLI and ThreadingHTTPServer integration tests for leasing_rec_feats."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from leasing_rec_feats.cli import main as cli_main
from leasing_rec_feats.server import create_http_server


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


class TestEndToEndLeasing(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self._tmp.name) / "e2e_leasing.db")
        self.server, _ = create_http_server("127.0.0.1", 0, db_path=self.db_path)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3.0)
        self._tmp.cleanup()

    def _request(self, method: str, path: str, payload: dict | None = None) -> tuple[int, dict]:
        url = f"http://127.0.0.1:{self.port}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_http_healthz_and_routes_manifest(self) -> None:
        status, health = self._request("GET", "/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["active_schema_id"], "rig-feat-v1")

        r_status, routes = self._request("GET", "/routes")
        self.assertEqual(r_status, 200)
        patterns = {r["pattern"] for r in routes["routes"]}
        self.assertIn("^/api/features/build$", patterns)
        self.assertIn("^/api/schemas/promote$", patterns)

    def test_http_build_features_upgrade_and_lineage_replay(self) -> None:
        stream = json.loads((_project_root() / "sample_data" / "telemetry_stream.json").read_text(encoding="utf-8"))
        st1, out1 = self._request("POST", "/api/features/build", stream)
        self.assertEqual(st1, 200)
        self.assertEqual(out1["active_schema_id"], "rig-feat-v1")

        st_s, schemas = self._request("GET", "/api/schemas")
        self.assertEqual(st_s, 200)
        v2 = next(s for s in schemas["schemas"] if s["schema_id"] == "rig-feat-v2")

        st_p, promo = self._request(
            "POST",
            "/api/schemas/promote",
            {"schema_id": "rig-feat-v2", "expected_lock_version": v2["lock_version"]},
        )
        self.assertEqual(st_p, 200)
        self.assertEqual(promo["promotion"]["new_status"], "ACTIVE")

        st2, out2 = self._request(
            "POST",
            "/api/features/build",
            {**stream, "source_schema_id": "rig-feat-v1"},
        )
        self.assertEqual(st2, 200)
        self.assertEqual(out2["active_schema_id"], "rig-feat-v2")
        self.assertEqual(out2["cache_misses"], 4)

        st_l, lin = self._request("GET", "/api/lineage?limit=10")
        self.assertEqual(st_l, 200)
        self.assertGreaterEqual(lin["count"], 8)

    def test_http_stale_lock_returns_409_conflict(self) -> None:
        st, body = self._request(
            "POST",
            "/api/schemas/promote",
            {"schema_id": "rig-feat-v2", "expected_lock_version": 888},
        )
        self.assertEqual(st, 409)
        self.assertEqual(body["code"], "STALE_SCHEMA_CONFLICT")

    def test_http_audit_invariance_endpoint(self) -> None:
        stream = json.loads((_project_root() / "sample_data" / "telemetry_stream.json").read_text(encoding="utf-8"))
        st, inv = self._request("POST", "/api/audit/invariance", stream)
        self.assertEqual(st, 200)
        self.assertTrue(inv["invariant_passed"])
        self.assertLess(inv["max_bucket_weight_diff"], 1e-6)

    def test_http_degraded_decode_and_drift_check(self) -> None:
        degraded = json.loads((_project_root() / "sample_data" / "degraded_telemetry.json").read_text(encoding="utf-8"))
        st_d, dec = self._request("POST", "/api/decode", degraded)
        self.assertEqual(st_d, 200)
        self.assertGreaterEqual(dec["degraded_count"], 2)

        st_f, feat = self._request("POST", "/api/features/build", degraded)
        self.assertEqual(st_f, 200)
        self.assertGreaterEqual(feat["fallback_count"], 2)

    def test_cli_demo_degraded_and_audit_subcommands(self) -> None:
        cli_db = str(Path(self._tmp.name) / "cli_e2e.db")
        for cmd in ("demo", "degraded", "audit"):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = cli_main(["--db-path", cli_db, cmd])
            self.assertEqual(code, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["mode"], cmd)


if __name__ == "__main__":
    unittest.main()
