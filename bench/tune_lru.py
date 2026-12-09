import json, subprocess, sys
from pathlib import Path
ROOT = Path("/workspace")
POLICY = json.loads((ROOT / "configs" / "leasing_policy.json").read_text())
ROLLOUT = json.loads((ROOT / "sample_data" / "schema_rollout.json").read_text())

def measure(n, mem_entries):
    pol = json.loads(json.dumps(POLICY))
    pol["cache"]["memory_entries"] = mem_entries
    code = f'''
import sys, json, time, tracemalloc, tempfile
from pathlib import Path
sys.path.insert(0, {str(ROOT/"src")!r})
from leasing_rec_feats.lease_lineage_store import LeaseLineageStoreService
policy=json.loads({json.dumps(json.dumps(pol))})
rollout=json.loads({json.dumps(json.dumps(ROLLOUT))})
def sf(n):
    b={{"frame_id":"F","rig_id":"R","region":"east_china","rig_category":"excavator","tonnage_raw":"21.5 t",
       "engine_hours_raw":"100420.5 h","hydraulic_pressure_raw":"24.8 MPa","fuel_burn_lph":"18.6",
       "ambient_temp_c":"22.4","utilization_ratio":"0.78","event_ts":"2026-12-05T07:15:00Z","split_tag":"train"}}
    return [dict(b, frame_id=f"FRM-BENCH-{{i:06d}}", rig_id=f"RIG-BENCH-{{i%50:03d}}") for i in range(n)]
with tempfile.TemporaryDirectory() as tmp:
    eng=LeaseLineageStoreService(Path(tmp)/"t.db", policy); eng.bootstrap_schemas(rollout["schemas"])
    frames=sf({n})
    tracemalloc.start()
    for sb in eng.iter_feature_sub_batches(batch_id="t", raw_frames=frames, cutoff_ts_utc="2026-12-05T08:00:00Z"): pass
    _,peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
    # second pass to measure cache hits via WAL
    r2=eng.build_feature_frames(batch_id="t2", raw_frames=frames, cutoff_ts_utc="2026-12-05T08:00:00Z", persist_lineage=False)
    print(json.dumps({{"peak_mb":round(peak/1048576,3),"hits":r2.cache_hits,"misses":r2.cache_misses}}))
'''
    out=subprocess.run([sys.executable,"-I","-c",code],capture_output=True,text=True,check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])

for n in (256, 1000):
    for me in (32, 64, 128, 256):
        print(f"n={n} memory_entries={me}", measure(n, me))
