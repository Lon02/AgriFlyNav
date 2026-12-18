"""Core prompt, visual memory, early-stop guard, and terminal-stopping protocol
for AgriFly-Agent.

Directly mirrors Sections 4.1-4.3 and 5.3 of the manuscript:
  - Section 4.1: Qwen2.5-VL-3B-Instruct prompt formatting and structured
    two-line output parsing (KEYFRAME: YES/NO, ACTION: <ACTION_NAME>).
  - Section 4.2: Compact FIFO visual memory (K = 2) with event-driven updates
    u_t = (v_t AND k_t) OR I[a_tilde_t != a_exec_{t-1}], plus K = 0 and
    Uniform (stride = 3) ablation modes reported in Table 8.
  - Section 4.3: Privileged terminal stopping (+Terminal) with nearest-start
    tie-breaking, uniform active top-1 candidate retention across low-margin
    cases, 20 m horizontal stop trigger, and the 12-decision early-stop guard
    (STOP -> FORWARD for decision_index < 12).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Generic, Sequence, TypeVar

from .actions import AGRIFLY_ACTION_NAMES, Action

T = TypeVar("T")

AGRIFLY_AGENT_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
AGRIFLY_ACTION_SET = frozenset(AGRIFLY_ACTION_NAMES)
_ACTION_RE = re.compile(
    r"\b(" + "|".join(re.escape(name) for name in AGRIFLY_ACTION_NAMES) + r")\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class AgentDecision:
    """Parsed autoregressive decision emitted by the multimodal navigator."""

    action: Action | None
    valid: bool
    store_keyframe: bool
    keyframe_valid: bool
    raw_response: str


def format_agent_target(
    action: Action | str,
    store_keyframe: bool,
    response_order: str = "keyframe_first",
) -> str:
    """Format the two-line supervised training target (KEYFRAME + ACTION)."""
    name = action.name if isinstance(action, Action) else str(action).strip().upper()
    if name not in AGRIFLY_ACTION_SET:
        raise ValueError(f"Unsupported AgriFly-Agent action: {action!r}")
    keyframe_line = f"KEYFRAME: {'YES' if store_keyframe else 'NO'}"
    action_line = f"ACTION: {name}"
    if response_order == "keyframe_first":
        return f"{keyframe_line}\n{action_line}"
    if response_order == "action_first":
        return f"{action_line}\n{keyframe_line}"
    raise ValueError(f"Unsupported response_order: {response_order!r}")


def parse_action_response(response: str) -> tuple[Action | None, bool]:
    """Parse ACTION from model output; falls back to first valid action token."""
    text = str(response).strip()
    explicit = re.search(
        r"\bACTION\s*:\s*(" + "|".join(AGRIFLY_ACTION_NAMES) + r")\b",
        text,
        flags=re.IGNORECASE,
    )
    match = explicit or _ACTION_RE.search(text)
    if match is None:
        return None, False
    return Action[match.group(1).upper()], True


def parse_keyframe_response(response: str) -> tuple[bool, bool]:
    """Parse KEYFRAME: YES/NO retention flag and validity indicator v_t."""
    match = re.search(r"\bKEYFRAME\s*:\s*(YES|NO)\b", str(response), flags=re.IGNORECASE)
    if match is None:
        return False, False
    return match.group(1).upper() == "YES", True


def parse_agent_decision(response: str) -> AgentDecision:
    """Parse both action and keyframe flag from a raw model response."""
    action, valid = parse_action_response(response)
    store_kf, kf_valid = parse_keyframe_response(response)
    return AgentDecision(
        action=action,
        valid=valid,
        store_keyframe=store_kf,
        keyframe_valid=kf_valid,
        raw_response=response,
    )


def navigation_prompt(
    instruction: str,
    history_count: int,
    previous_action: str = "START",
    execution_feedback: str | None = None,
    response_order: str = "keyframe_first",
) -> str:
    """Construct the exact multimodal user prompt supplied to AgriFly-Agent."""
    if history_count < 0:
        raise ValueError("history_count must be non-negative")
    prev = str(previous_action).strip().upper()
    if prev != "START" and prev not in AGRIFLY_ACTION_SET:
        raise ValueError(f"Invalid previous_action: {previous_action!r}")
    if response_order not in {"keyframe_first", "action_first"}:
        raise ValueError(f"Unsupported response_order: {response_order!r}")

    image_description = (
        "The image is the current UAV observation."
        if history_count == 0
        else (
            f"The first {history_count} images are selected historical keyframes in "
            "temporal order, and the final image is the current UAV observation."
        )
    )
    actions = ", ".join(AGRIFLY_ACTION_NAMES)
    feedback = (
        ""
        if not execution_feedback
        else f"Execution feedback: {execution_feedback.strip()}\n"
    )
    response_lines = (
        "ACTION: <ACTION_NAME>\nKEYFRAME: <YES_OR_NO>."
        if response_order == "action_first"
        else "KEYFRAME: <YES_OR_NO>\nACTION: <ACTION_NAME>."
    )
    return (
        "You are AgriFly-Agent, an agricultural UAV navigation policy. "
        f"{image_description}\n"
        f"Navigation instruction: {instruction.strip()}\n"
        f"Previous executed action: {prev}.\n"
        f"{feedback}"
        "Choose exactly one next action using visible evidence and the route history. "
        "Choose STOP only after the final target described by the instruction is "
        "visually verified and centered; route landmarks alone are not terminal evidence. "
        "Also decide whether the current observation should be retained as a salient "
        "route keyframe for future decisions. Do not output coordinates, explanations, "
        "or additional actions. "
        f"Valid actions: {actions}.\n"
        "Answer with exactly two lines:\n"
        f"{response_lines}"
    )


class VisualMemoryBuffer(Generic[T]):
    """FIFO compact visual memory implementing Section 4.2 and Table 8 ablations.

    Modes:
      - 'event_driven' (default AgriFly-Agent, K = 2): retains frame when
        (keyframe_valid AND store_keyframe) OR (requested_action != prev_executed).
      - 'uniform' (Table 8 ablation, K = 2, stride = 3): retains every N-th decision.
      - 'none' (Table 8 ablation, K = 0): no historical frames retained.
    """

    def __init__(
        self,
        capacity: int = 2,
        mode: str = "event_driven",
        uniform_stride: int = 3,
    ) -> None:
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        if mode not in {"event_driven", "uniform", "none"}:
            raise ValueError(f"Unsupported visual memory mode: {mode!r}")
        if mode == "uniform" and uniform_stride < 1:
            raise ValueError("uniform_stride must be >= 1")
        self.capacity = 0 if mode == "none" else capacity
        self.mode = mode
        self.uniform_stride = uniform_stride
        self._frames: list[T] = []

    @property
    def frames(self) -> tuple[T, ...]:
        """Retained frames in chronological order (oldest first)."""
        return tuple(self._frames)

    def reset(self) -> None:
        self._frames.clear()

    def should_retain(
        self,
        *,
        step_index: int,
        keyframe_valid: bool,
        store_keyframe: bool,
        requested_action: Action | None,
        previous_executed_action: Action | None,
    ) -> bool:
        """Evaluate memory-update indicator u_t (Eq. 7 in Section 4.2)."""
        if self.capacity <= 0 or self.mode == "none":
            return False
        if self.mode == "uniform":
            return (step_index % self.uniform_stride) == 0
        action_changed = (
            requested_action is not None
            and previous_executed_action is not None
            and requested_action != previous_executed_action
        )
        return (keyframe_valid and store_keyframe) or action_changed

    def update(
        self,
        frame: T,
        *,
        step_index: int,
        keyframe_valid: bool,
        store_keyframe: bool,
        requested_action: Action | None,
        previous_executed_action: Action | None,
    ) -> bool:
        """Conditionally append frame and enforce FIFO capacity."""
        retained = self.should_retain(
            step_index=step_index,
            keyframe_valid=keyframe_valid,
            store_keyframe=store_keyframe,
            requested_action=requested_action,
            previous_executed_action=previous_executed_action,
        )
        if retained:
            self._frames.append(frame)
            if len(self._frames) > self.capacity:
                self._frames = self._frames[-self.capacity :]
        return retained


@dataclass(frozen=True)
class EndpointCandidate:
    """Candidate scene entity evaluated by the privileged +Terminal module."""

    entity_id: str
    xy: tuple[float, float]
    score: float


def select_terminal_candidate(
    candidates: Sequence[EndpointCandidate],
    start_xy: tuple[float, float],
) -> tuple[EndpointCandidate | None, float]:
    """Select the top-ranked scene element and return (candidate, score_margin).

    Matches Section 4.3:
      - Ranks candidates by descending semantic/spatial match score.
      - Breaks exact top-score ties by selecting the candidate nearest start_xy
        (and deterministically by entity_id if distances are also identical).
      - Computes top-1 minus top-2 score margin while keeping the top-ranked
        candidate active even when margin is small so stopping is evaluated
        uniformly across episodes.
    """
    if not candidates:
        return None, 0.0
    ordered = sorted(
        candidates,
        key=lambda c: (
            -c.score,
            math.hypot(c.xy[0] - start_xy[0], c.xy[1] - start_xy[1]),
            c.entity_id,
        ),
    )
    top1 = ordered[0]
    margin = (top1.score - ordered[1].score) if len(ordered) > 1 else top1.score
    return top1, margin


def apply_terminal_stop_override(
    policy_action: Action,
    uav_xy: tuple[float, float],
    selected_candidate: EndpointCandidate | None,
    *,
    stop_radius_m: float = 20.0,
) -> tuple[Action, bool]:
    """Privileged +Terminal intervention: request STOP within stop_radius_m of candidate."""
    if selected_candidate is None:
        return policy_action, False
    dist_xy = math.hypot(
        uav_xy[0] - selected_candidate.xy[0],
        uav_xy[1] - selected_candidate.xy[1],
    )
    if dist_xy <= stop_radius_m:
        return Action.STOP, True
    return policy_action, False


def apply_early_stop_guard(
    requested_action: Action,
    decision_index: int,
    *,
    min_decisions_before_stop: int = 12,
) -> tuple[Action, bool]:
    """Convert any STOP requested before min_decisions_before_stop into FORWARD.

    Matches Section 4.3 and the rollout guard analyzed in Section 5.3.
    """
    if requested_action == Action.STOP and decision_index < min_decisions_before_stop:
        return Action.FORWARD, True
    return requested_action, False
