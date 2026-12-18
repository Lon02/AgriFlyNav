#!/usr/bin/env python3
"""Validate sample episode schema and protocol invariants for AgriFlyNav."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agriflynav.agent_core import navigation_prompt

SAMPLE_PATH = ROOT / "data_samples" / "sample_episodes_test_unseen.jsonl"
REQUIRED_FIELDS = {
    "episode_id",
    "scene_id",
    "split",
    "task_type",
    "instruction",
    "start",
    "goal",
    "success_radius_m",
    "max_steps",
    "shortest_path_m",
    "target_id",
    "target",
}
EXPECTED_TASKS = {
    "crop_inspection",
    "anomaly_localization",
    "facility_navigation",
    "landmark_navigation",
    "long_horizon_navigation",
}


def main() -> None:
    lines = SAMPLE_PATH.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 10, f"Expected 10 sample episodes, got {len(lines)}"
    tasks: dict[str, int] = {}
    for line in lines:
        ep = json.loads(line)
        missing = REQUIRED_FIELDS - set(ep.keys())
        assert not missing, f"Episode {ep.get('episode_id')} missing fields: {missing}"
        assert ep["split"] == "test_unseen", f"Unexpected split: {ep['split']}"
        assert ep["success_radius_m"] == 20.0, f"Unexpected radius: {ep['success_radius_m']}"
        assert ep["shortest_path_m"] > 0.0
        prompt = navigation_prompt(ep["instruction"], history_count=2, previous_action="FORWARD")
        assert "Valid actions: FORWARD, TURN_LEFT, TURN_RIGHT, ASCEND, DESCEND, LOOK_DOWN, STOP." in prompt
        tasks[ep["task_type"]] = tasks.get(ep["task_type"], 0) + 1

    assert set(tasks) == EXPECTED_TASKS and all(v == 2 for v in tasks.values()), tasks
    print(f"[PASS] Schema & prompt check passed for {len(lines)} test_unseen sample episodes: {tasks}")


if __name__ == "__main__":
    main()
