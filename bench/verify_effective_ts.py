import sys, tempfile, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from leasing_rec_feats.cli import load_policy, load_sample_json
from leasing_rec_feats.lease_lineage_store import LeaseLineageStoreService

with tempfile.TemporaryDirectory() as tmp:
    eng = LeaseLineageStoreService(Path(tmp)/"e.db", load_policy())
    rollout = load_sample_json("schema_rollout.json")
    eng.bootstrap_schemas(rollout["schemas"])
    tpl = load_sample_json("telemetry_stream.json")["frames"][0]
    # One frame clearly inside v1 window, one clearly inside v2 window.
    old, new = dict(tpl), dict(tpl)
    old["frame_id"], old["rig_id"], old["event_ts"] = "OLD-F", "OLD-R", "2026-11-20T10:00:00Z"
    new["frame_id"], new["rig_id"], new["event_ts"] = "NEW-F", "NEW-R", "2026-12-20T10:00:00Z"
    cutoff = "2026-12-05T08:00:00Z"

    # Before promotion only v1 is ACTIVE/live.
    pre = eng.build_feature_frames(batch_id="pre", raw_frames=[old, new], cutoff_ts_utc=cutoff,
                                   effective_at_ts=True, persist_lineage=False)
    print("pre-promotion resolved:", [v["schema_id"] for v in pre.resolved_versions])

    v2 = eng.schemas.get_schema("rig-feat-v2")
    eng.upgrade_schema_and_propagate(schema_id="rig-feat-v2", expected_lock_version=v2.lock_version,
                                     cutoff_ts_utc=cutoff, training_payloads=[])
    post = eng.build_feature_frames(batch_id="post", raw_frames=[old, new], cutoff_ts_utc=cutoff,
                                    effective_at_ts=True, persist_lineage=True)
    by_id = {f["frame_id"]: f["schema_id"] for f in post.frames}
    print("post-promotion per-frame schema:", by_id)
    lin = eng.list_lineage(batch_id="post")
    print("lineage pinned:", [(e.frame_id, e.schema_id, e.schema_lock_version) for e in lin])

    # Default (legacy) path still uses the current ACTIVE contract for both frames.
    legacy = eng.build_feature_frames(batch_id="leg", raw_frames=[old, new], cutoff_ts_utc=cutoff,
                                      effective_at_ts=False, persist_lineage=False)
    print("legacy default schema for both:", legacy.active_schema_id)
    assert by_id == {"OLD-F": "rig-feat-v1", "NEW-F": "rig-feat-v2"}, by_id
    assert legacy.active_schema_id == "rig-feat-v2"
    print("OK: effective_at_ts pins each frame to its actually-effective version")
