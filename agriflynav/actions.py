"""Discrete seven-action UAV interface and kinematic constraints for AgriFlyNav.

Aligns with Section 3.1 (Task definition) and Section 3.4 (Evaluation protocol)
of the manuscript:
  - 7 benchmark actions: FORWARD, TURN_LEFT, TURN_RIGHT, ASCEND, DESCEND,
    LOOK_DOWN, and STOP.
  - Physical step sizes: 2.0 m forward, 1.0 m vertical, +/-15 deg yaw,
    -15 deg gimbal pitch, altitude bounds [2.0 m, 30.0 m].
  - Macro-action duration cap: up to 10 consecutive atomic steps per decision.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Action(IntEnum):
    """Canonical integer IDs matching the closed-loop simulator protocol."""

    FORWARD = 0
    TURN_LEFT = 1
    TURN_RIGHT = 2
    ASCEND = 3
    DESCEND = 4
    LOOK_DOWN = 7
    STOP = 8


AGRIFLY_ACTIONS: tuple[Action, ...] = (
    Action.FORWARD,
    Action.TURN_LEFT,
    Action.TURN_RIGHT,
    Action.ASCEND,
    Action.DESCEND,
    Action.LOOK_DOWN,
    Action.STOP,
)
AGRIFLY_ACTION_NAMES: tuple[str, ...] = tuple(a.name for a in AGRIFLY_ACTIONS)
AGRIFLY_ACTION_TO_INDEX: dict[Action, int] = {
    action: idx for idx, action in enumerate(AGRIFLY_ACTIONS)
}

# Median consecutive atomic spans used in run-length macro execution (capped at 10).
MACRO_ACTION_DURATIONS: dict[Action, int] = {
    Action.FORWARD: 10,
    Action.TURN_LEFT: 1,
    Action.TURN_RIGHT: 1,
    Action.ASCEND: 10,
    Action.DESCEND: 6,
    Action.LOOK_DOWN: 1,
    Action.STOP: 1,
}


@dataclass(frozen=True)
class ActionConfig:
    """Physical step sizes and operational bounds of the discrete UAV interface."""

    forward_step_m: float = 2.0
    vertical_step_m: float = 1.0
    yaw_step_deg: float = 15.0
    gimbal_step_deg: float = 15.0
    min_altitude_m: float = 2.0
    max_altitude_m: float = 30.0
    max_macro_atomic_steps: int = 10


def action_to_index(action: Action) -> int:
    """Map an AgriFlyNav Action enum to its dense 0..6 class index."""
    if action not in AGRIFLY_ACTION_TO_INDEX:
        raise ValueError(f"Unsupported AgriFlyNav action: {action!r}")
    return AGRIFLY_ACTION_TO_INDEX[action]


def action_from_index(index: int) -> Action:
    """Map a dense 0..6 class index back to its Action enum."""
    if index < 0 or index >= len(AGRIFLY_ACTIONS):
        raise IndexError(f"Action index out of range [0, 6]: {index}")
    return AGRIFLY_ACTIONS[index]


def action_duration(action: Action, execution_mode: str = "atomic") -> int:
    """Return atomic step count executed for a single decision."""
    if execution_mode == "atomic":
        return 1
    if execution_mode == "macro":
        return MACRO_ACTION_DURATIONS[action]
    raise ValueError(f"Unsupported execution_mode: {execution_mode!r}")


def enforce_altitude_limits(
    action: Action,
    altitude_m: float,
    config: ActionConfig | None = None,
) -> tuple[Action | None, str | None]:
    """Block ASCEND/DESCEND requests that would violate operational altitude bounds."""
    cfg = config or ActionConfig()
    if action == Action.ASCEND and altitude_m >= cfg.max_altitude_m:
        return None, "maximum_altitude_clamp"
    if action == Action.DESCEND and altitude_m <= cfg.min_altitude_m:
        return None, "minimum_altitude_clamp"
    return action, None
