import json, subprocess, sys
from pathlib import Path

ROOT = Path("/workspace")
POLICY = json.loads((ROOT / "configs" / "leasing_policy.json").read_text())
ROLLOUT = json.loads((ROOT / "sample_data" / "schema_rollout.json").read_text())

TEMPLATE_CODE = r'''
def synth_frames(n):
    base = {"frame_id":"F","rig_id":"R","region":"east_china","rig_category":"excavator",
         "tonnage_raw":"21.5 t","engine_hours_raw":"100420.5 h","hydraulic_pressure_raw":"24.8 MPa",
         "fuel_burn_lph":"18.6","ambient_temp_c":"22.4","utilization_ratio":"0.78",
         "event_ts":"2026-12-05T07:15:00Z","split_tag":"train"}
    out=[]
    for i in range(n):
        f=dict(base); f["frame_id"]=f"FRM-BENCH-{i:06d}"; f["rig_id"]=f"RIG-BENCH-{i%50:03d}"; out.append(f)
    return out
'''


def measure(src_path: str, n: int) -> dict:
    code = f'''
import sys, json, time, tracemalloc, tempfile
from pathlib import Path
sys.path.insert(0, {src_path!r})
{TEMPLATE_CODE}
from leasing_rec_feats.lease_lineage_store import LeaseLineageStoreService
policy = json.loads({json.dumps(json.dumps(POLICY))})
rollout = json.loads({json.dumps(json.dumps(ROLLOUT))})
with tempfile.TemporaryDirectory() as tmp:
    eng = LeaseLineageStoreService(Path(tmp)/"m.db", policy)
    eng.bootstrap_schemas(rollout["schemas"])
    frames = synth_frames({n})
    tracemalloc.start()
    t0=time.perf_counter()
    if hasattr(eng, "iter_feature_sub_batches"):
        for sb in eng.iter_feature_sub_batches(batch_id="m", raw_frames=frames,
                                               cutoff_ts_utc="2026-12-05T08:00:00Z"):
            pass
    else:
        eng.build_feature_frames(batch_id="m", raw_frames=frames, cutoff_ts_utc="2026-12-05T08:00:00Z")
    el=time.perf_counter()-t0
    _,peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
    print(json.dumps({{"elapsed_s":round(el,4),"per_frame_ms":round(el/{n}*1000,4),
                      "peak_mb":round(peak/1048576,3)}}))
'''
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    rows = []
    for n in (256, 1000, 2000, 4000):
        old = measure("/tmp/oldsrc/src", n)
        new = measure(str(ROOT / "src"), n)
        rows.append({
            "frames": n,
            "old_ms_per_frame": old["per_frame_ms"],
            "new_ms_per_frame": new["per_frame_ms"],
            "latency_speedup_x": round(old["per_frame_ms"] / new["per_frame_ms"], 1),
            "old_peak_mb": old["peak_mb"],
            "new_peak_mb": new["peak_mb"],
            "new_vs_old_memory_pct": round(100 * new["peak_mb"] / old["peak_mb"], 1),
        })
    print(json.dumps(rows, indent=2))
