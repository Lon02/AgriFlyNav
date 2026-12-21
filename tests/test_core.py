"""Unit tests verifying AgriFlyNav core actions, agent logic, and metrics."""
from __future__ import annotations

import math
import unittest

from agriflynav.actions import (
    AGRIFLY_ACTIONS,
    Action,
    ActionConfig,
    action_duration,
    action_from_index,
    action_to_index,
    enforce_altitude_limits,
)
from agriflynav.agent_core import (
    EndpointCandidate,
    SceneInventoryItem,
    VisualMemoryBuffer,
    apply_early_stop_guard,
    apply_terminal_stop_override,
    format_agent_target,
    navigation_prompt,
    parse_agent_decision,
    score_endpoint_candidates,
    select_terminal_candidate,
)
from agriflynav.metrics import (
    cohen_kappa,
    compute_episode_metrics,
    compute_ndtw,
    compute_normalized_center_offset_from_bbox,
    exact_mcnemar_p,
    gwet_ac1,
    paired_bootstrap_diff_ci,
    wilson_ci_95,
)


class TestActions(unittest.TestCase):
    def test_seven_actions_and_roundtrip(self) -> None:
        self.assertEqual(len(AGRIFLY_ACTIONS), 7)
        for idx, act in enumerate(AGRIFLY_ACTIONS):
            self.assertEqual(action_to_index(act), idx)
            self.assertEqual(action_from_index(idx), act)

    def test_altitude_limits_and_macro_cap(self) -> None:
        cfg = ActionConfig()
        self.assertEqual(cfg.forward_step_m, 2.0)
        self.assertEqual(cfg.vertical_step_m, 1.0)
        self.assertEqual(cfg.yaw_step_deg, 15.0)
        self.assertEqual(cfg.max_macro_atomic_steps, 10)
        self.assertEqual(action_duration(Action.FORWARD, "macro"), 10)
        self.assertEqual(action_duration(Action.FORWARD, "atomic"), 1)
        self.assertEqual(enforce_altitude_limits(Action.DESCEND, 2.0), (None, "minimum_altitude_clamp"))
        self.assertEqual(enforce_altitude_limits(Action.ASCEND, 30.0), (None, "maximum_altitude_clamp"))
        self.assertEqual(enforce_altitude_limits(Action.FORWARD, 2.0), (Action.FORWARD, None))


class TestAgentCore(unittest.TestCase):
    def test_prompt_and_parser(self) -> None:
        prompt = navigation_prompt("Fly toward the grain silo and stop.", history_count=2, previous_action="FORWARD")
        self.assertIn("first 2 images are selected historical keyframes", prompt)
        self.assertIn("Previous executed action: FORWARD.", prompt)

        target = format_agent_target(Action.TURN_LEFT, store_keyframe=True)
        self.assertEqual(target, "KEYFRAME: YES\nACTION: TURN_LEFT")
        dec = parse_agent_decision(target)
        self.assertTrue(dec.valid)
        self.assertEqual(dec.action, Action.TURN_LEFT)
        self.assertTrue(dec.keyframe_valid)
        self.assertTrue(dec.store_keyframe)

    def test_visual_memory_eq7_and_ablations(self) -> None:
        # Event-driven K=2 FIFO (Eq. 7)
        mem = VisualMemoryBuffer[str](capacity=2, mode="event_driven")
        # Positive keyframe retains frame
        self.assertTrue(mem.update("f0", step_index=0, keyframe_valid=True, store_keyframe=True, requested_action=Action.FORWARD, previous_executed_action=None))
        # Same action & KEYFRAME=NO does NOT retain
        self.assertFalse(mem.update("f1", step_index=1, keyframe_valid=True, store_keyframe=False, requested_action=Action.FORWARD, previous_executed_action=Action.FORWARD))
        # Action transition retains even when KEYFRAME=NO
        self.assertTrue(mem.update("f2", step_index=2, keyframe_valid=True, store_keyframe=False, requested_action=Action.TURN_LEFT, previous_executed_action=Action.FORWARD))
        # FIFO drops oldest frame when capacity 2 exceeded
        self.assertTrue(mem.update("f3", step_index=3, keyframe_valid=True, store_keyframe=True, requested_action=Action.TURN_LEFT, previous_executed_action=Action.TURN_LEFT))
        self.assertEqual(mem.frames, ("f2", "f3"))

        # K=0 ablation
        mem_k0 = VisualMemoryBuffer[str](capacity=0, mode="none")
        self.assertFalse(mem_k0.update("f0", step_index=0, keyframe_valid=True, store_keyframe=True, requested_action=Action.FORWARD, previous_executed_action=None))
        self.assertEqual(mem_k0.frames, ())

        # Uniform stride=3 K=2 ablation
        mem_u = VisualMemoryBuffer[str](capacity=2, mode="uniform", uniform_stride=3)
        for s in range(7):
            mem_u.update(f"f{s}", step_index=s, keyframe_valid=False, store_keyframe=False, requested_action=Action.FORWARD, previous_executed_action=Action.FORWARD)
        self.assertEqual(mem_u.frames, ("f3", "f6"))

    def test_terminal_grounding_tie_break_and_early_stop_guard(self) -> None:
        cands = [
            EndpointCandidate("plot_far", (100.0, 0.0), score=0.80),
            EndpointCandidate("plot_near", (15.0, 0.0), score=0.80),
            EndpointCandidate("plot_low", (5.0, 0.0), score=0.79),
        ]
        selected, margin = select_terminal_candidate(cands, start_xy=(0.0, 0.0))
        assert selected is not None
        self.assertEqual(selected.entity_id, "plot_near")
        self.assertAlmostEqual(margin, 0.0)

        # Within 20 m -> requests STOP
        act, overridden = apply_terminal_stop_override(Action.FORWARD, (10.0, 0.0), selected, stop_radius_m=20.0)
        self.assertTrue(overridden)
        self.assertEqual(act, Action.STOP)

        # Early-stop guard converts STOP at decision < 12 into FORWARD
        guarded, suppressed = apply_early_stop_guard(Action.STOP, decision_index=5, min_decisions_before_stop=12)
        self.assertTrue(suppressed)
        self.assertEqual(guarded, Action.FORWARD)
        # Decision >= 12 allows STOP
        allowed, suppressed2 = apply_early_stop_guard(Action.STOP, decision_index=12, min_decisions_before_stop=12)
        self.assertFalse(suppressed2)
        self.assertEqual(allowed, Action.STOP)

        # Rule-based candidate scoring (Section 4.3) prefers matching final clause & direction
        inv = [
            SceneInventoryItem("L01", "facility", "northern grain silo", ("grain silo", "northern grain silo"), (0.0, 120.0)),
            SceneInventoryItem("L02", "facility", "southern pump station", ("pump station", "southern pump station"), (0.0, -120.0)),
        ]
        scored = score_endpoint_candidates(
            "Fly above the crop rows; finally, head straight toward the northern grain silo and stop.",
            inv,
            start_xy=(0.0, 0.0),
            target_kind_hints={"facility"},
        )
        top, margin2 = select_terminal_candidate(scored, start_xy=(0.0, 0.0))
        assert top is not None
        self.assertEqual(top.entity_id, "L01")
        self.assertGreater(margin2, 1.0)


class TestMetrics(unittest.TestCase):
    def test_normalized_centering_exact_640x360(self) -> None:
        # Exact center bbox -> 0.0 offset
        self.assertAlmostEqual(
            compute_normalized_center_offset_from_bbox(310, 170, 329, 189, 640, 360),
            0.0,
            places=6,
        )
        # Non-square aspect ratio test matching summarize_ue_final_view_segmentation_metrics.py:
        # bbox centered at x=479.25 (cx_norm = 0.75), y=179.5 (cy_norm = 0.5)
        # expected offset = |0.75 - 0.5| / sqrt(0.5) = 0.25 / sqrt(0.5) = 0.353553...
        off = compute_normalized_center_offset_from_bbox(479.25, 179.5, 479.25, 179.5, 640, 360)
        self.assertAlmostEqual(off, 0.25 / math.sqrt(0.5), places=6)

    def test_episode_metrics_and_joint_scores(self) -> None:
        ref = [(0.0, 0.0, 10.0), (10.0, 0.0, 10.0), (20.0, 0.0, 10.0)]
        ok = compute_episode_metrics(
            exec_traj=ref,
            ref_traj=ref,
            goal_xy=(20.0, 0.0),
            stopped_by_model=True,
            shortest_path_m=20.0,
            target_mask_pixels=1500,
            target_bbox_xyxy=(290, 150, 350, 210),
        )
        self.assertEqual(ok["SR"], 1)
        self.assertEqual(ok["OSR"], 1)
        self.assertEqual(ok["Visible"], 1)
        self.assertEqual(ok["V&C"], 1)
        self.assertEqual(ok["SR_and_Vis"], 1)
        self.assertEqual(ok["SR_and_VC"], 1)
        self.assertAlmostEqual(float(ok["nDTW"]), 1.0, places=9)

        # Visible in corner -> Visible=1, V&C=0
        off = compute_episode_metrics(
            exec_traj=ref,
            ref_traj=ref,
            goal_xy=(20.0, 0.0),
            stopped_by_model=True,
            shortest_path_m=20.0,
            target_mask_pixels=20,
            target_bbox_xyxy=(590, 320, 620, 350),
        )
        self.assertEqual(off["Visible"], 1)
        self.assertEqual(off["V&C"], 0)
        self.assertEqual(off["SR_and_Vis"], 1)
        self.assertEqual(off["SR_and_VC"], 0)
        self.assertAlmostEqual(compute_ndtw(ref, ref), 1.0)

    def test_statistical_helpers(self) -> None:
        lo, hi = wilson_ci_95(8, 465)
        self.assertAlmostEqual(lo, 0.87, delta=0.02)
        self.assertAlmostEqual(hi, 3.36, delta=0.02)
        self.assertAlmostEqual(exact_mcnemar_p(8, 0), 0.0078125, places=7)

        agree, ac1 = gwet_ac1([1] * 47 + [0] * 3, [1] * 50)
        self.assertAlmostEqual(agree, 94.0, places=3)
        self.assertAlmostEqual(ac1, 0.936, delta=0.002)
        self.assertAlmostEqual(cohen_kappa([1] * 47 + [0] * 3, [1] * 50), 0.0, places=6)

        boot = paired_bootstrap_diff_ci([10.0, 12.0, 14.0, 11.0], [20.0, 22.0, 24.0, 21.0], n_resamples=10000, seed=20261217)
        self.assertAlmostEqual(boot["mean_diff"], -10.0, places=6)
        self.assertLess(boot["ci95_hi"], 0.0)
        # Centered null bootstrap minimum p-value matches 1 / (10000 + 1) ~= 0.0001
        self.assertAlmostEqual(boot["p_value"], 1.0 / 10001.0, places=8)


if __name__ == "__main__":
    unittest.main()
