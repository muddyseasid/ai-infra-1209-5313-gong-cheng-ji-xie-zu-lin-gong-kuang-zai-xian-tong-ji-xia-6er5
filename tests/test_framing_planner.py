"""Unit tests for the system-driven online framing planner."""

from __future__ import annotations

import unittest

from leasing_rec_feats.lease_lineage_store.framing_planner import (
    FramingPolicy,
    estimate_frame_bytes,
    plan_sub_batches,
)


def _frame(idx: int, payload: str = "x") -> dict:
    return {"frame_id": f"F{idx}", "rig_id": f"R{idx}", "payload": payload * 10}


class TestFramingPlanner(unittest.TestCase):
    def test_empty_input_returns_no_sub_batches(self) -> None:
        self.assertEqual(plan_sub_batches([], FramingPolicy()), [])

    def test_single_sub_batch_when_under_budgets(self) -> None:
        frames = [_frame(i) for i in range(5)]
        plan = plan_sub_batches(frames, FramingPolicy(max_frames=100, max_bytes=10_000_000))
        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0].frame_positions, tuple(range(5)))

    def test_max_frames_forces_split_preserving_order(self) -> None:
        frames = [_frame(i) for i in range(10)]
        policy = FramingPolicy(max_frames=3, max_bytes=10_000_000, max_head_wait_ms=10_000)
        plan = plan_sub_batches(frames, policy)
        sizes = [len(p.frame_positions) for p in plan]
        self.assertEqual(sizes, [3, 3, 3, 1])
        # Every position appears once and order is preserved globally.
        flattened = [pos for p in plan for pos in p.frame_positions]
        self.assertEqual(flattened, list(range(10)))
        self.assertIn("MAX_FRAMES", plan[0].split_reasons)

    def test_max_bytes_forces_split(self) -> None:
        frames = [_frame(i, payload="y" * 100) for i in range(6)]
        one_size = estimate_frame_bytes(frames[0])
        policy = FramingPolicy(
            max_frames=1000,
            max_bytes=one_size * 2 + 1,
            max_head_wait_ms=10_000,
        )
        plan = plan_sub_batches(frames, policy)
        self.assertGreater(len(plan), 1)
        for sub in plan:
            self.assertLessEqual(sub.estimated_bytes, policy.max_bytes + one_size)
        self.assertTrue(any("MAX_BYTES" in p.split_reasons for p in plan))

    def test_head_wait_budget_flushes_early(self) -> None:
        frames = [_frame(i) for i in range(4)]
        ages = [0, 5, 200, 0]
        policy = FramingPolicy(max_frames=1000, max_bytes=10_000_000, max_head_wait_ms=100)
        plan = plan_sub_batches(frames, policy, arrival_age_ms=ages)
        # The third frame (age 200) crosses the wait budget and triggers a split before it.
        self.assertGreater(len(plan), 1)
        self.assertTrue(any("HEAD_WAIT_BUDGET" in p.split_reasons for p in plan))

    def test_age_length_mismatch_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_sub_batches([_frame(0)], FramingPolicy(), arrival_age_ms=[1, 2])

    def test_invalid_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FramingPolicy(max_frames=0)
        with self.assertRaises(ValueError):
            FramingPolicy(max_bytes=0)
        with self.assertRaises(ValueError):
            FramingPolicy(max_head_wait_ms=0)
        with self.assertRaises(ValueError):
            FramingPolicy(target_bytes=0, max_bytes=10)

    def test_target_bytes_adapts_when_larger_than_max_bytes(self) -> None:
        policy = FramingPolicy(max_bytes=100, target_bytes=999_999)
        self.assertEqual(policy.target_bytes, 100)

    def test_partition_covers_every_frame_exactly_once(self) -> None:
        frames = [_frame(i) for i in range(50)]
        plan = plan_sub_batches(frames, FramingPolicy(max_frames=7, max_bytes=1_000_000))
        flattened = sorted(pos for p in plan for pos in p.frame_positions)
        self.assertEqual(flattened, list(range(50)))


if __name__ == "__main__":
    unittest.main()
