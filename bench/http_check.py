import json, sys, tempfile, threading, urllib.request
from pathlib import Path
sys.path.insert(0, "/workspace/src")
from leasing_rec_feats.server import create_http_server

stream = json.loads(Path("/workspace/sample_data/telemetry_stream.json").read_text())
with tempfile.TemporaryDirectory() as tmp:
    srv, _ = create_http_server("127.0.0.1", 0, db_path=str(Path(tmp)/"h.db"))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True); t.start()
    def post(path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
            data=json.dumps(body).encode(), headers={"Content-Type":"application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=5) as r: return json.loads(r.read())
    # custom framing forces multiple sub-batches
    body = {**stream, "framing": {"max_frames": 2}, "effective_at_ts": True}
    out = post("/api/features/build", body)
    print("sub_batch_count:", out["sub_batch_count"], "(expect 2)")
    print("sub_batch_plan:", [(p["frame_count"], p["split_reasons"]) for p in out["sub_batch_plan"]])
    print("resolved_versions:", [(v["schema_id"], v["lock_version"]) for v in out["resolved_versions"]])
    inv = post("/api/audit/invariance", stream)
    print("invariance passed:", inv["invariant_passed"], "max_scalar_diff:", inv["max_scalar_diff"])
    srv.shutdown()
