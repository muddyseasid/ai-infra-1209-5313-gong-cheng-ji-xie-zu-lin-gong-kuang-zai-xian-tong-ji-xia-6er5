"""Reproduce single-vs-batch mismatch from in-request prior refit (clean state, no cache reuse)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leasing_rec_feats.cli import load_policy, load_sample_json  # noqa: E402
from leasing_rec_feats.lease_lineage_store import LeaseLineageStoreService  # noqa: E402

CUTOFF = "2026-12-05T08:00:00Z"


def make_engine(tmp: str, tag: str) -> LeaseLineageStoreService:
    eng = LeaseLineageStoreService(Path(tmp) / f"{tag}.db", load_policy())
    eng.bootstrap_schemas(load_sample_json("schema_rollout.json")["schemas"])
    return eng


def train_frames(prefix: str, n: int, util: float) -> list[dict]:
    tpl = load_sample_json("telemetry_stream.json")["frames"][0]
    out = []
    for i in range(n):
        f = dict(tpl)
        f["frame_id"] = f"{prefix}-TR-{i:03d}"
        f["rig_id"] = f"{prefix}-RIG-{i:03d}"
        f["utilization_ratio"] = str(util)
        f["event_ts"] = "2026-12-05T07:00:00Z"
        f["split_tag"] = "train"
        out.append(f)
    return out


def eval_frame(rid: str, util: float) -> dict:
    tpl = load_sample_json("telemetry_stream.json")["frames"][0]
    f = dict(tpl)
    f["frame_id"] = f"{rid}-F"
    f["rig_id"] = rid
    f["utilization_ratio"] = str(util)
    f["event_ts"] = "2026-12-05T09:00:00Z"
    f["split_tag"] = "eval"
    return f


def main() -> None:
    probe = eval_frame("RIG-PROBE", 0.40)
    with tempfile.TemporaryDirectory() as tmp:
        # Scenario A: probe alone (fresh engine, no train frames in request)
        eng_a = make_engine(tmp, "a")
        a = eng_a.build_feature_frames(batch_id="A", raw_frames=[probe], cutoff_ts_utc=CUTOFF, persist_lineage=False)

        # Scenario B: probe + many high-utilization train frames (fresh engine, different batch composition)
        eng_b = make_engine(tmp, "b")
        b = eng_b.build_feature_frames(
            batch_id="B",
            raw_frames=train_frames("B", 30, 0.95) + [probe],
            cutoff_ts_utc=CUTOFF,
            persist_lineage=False,
        )

        fa = next(x for x in a.frames if x["frame_id"] == "RIG-PROBE-F")
        fb = next(x for x in b.frames if x["frame_id"] == "RIG-PROBE-F")
        print(json.dumps({
            "scenario_A_utilization_final": fa["utilization_final"],
            "scenario_B_utilization_final": fb["utilization_final"],
            "diff": abs(fa["utilization_final"] - fb["utilization_final"]),
            "A_reasons": fa["reason_codes"],
            "B_reasons": fb["reason_codes"],
            "mismatch": fa["utilization_final"] != fb["utilization_final"],
        }, indent=2))


if __name__ == "__main__":
    main()
