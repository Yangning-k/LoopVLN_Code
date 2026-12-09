"""The LoopVLN dual-brain harness.

The outer reasoning loop asks System 2 for one tool call per decision (ADVANCE, SURVEY, BACKTRACK, CLIMB or
ARRIVE). ADVANCE opens the inner execution loop: System 1 predicts short action chunks for the delegated subgoal
while the harness monitors every primitive step, and an execution report closes the outer loop when System 1
signals DONE or LOST, the step monitor interrupts, or the action budget is spent. The decoupled route memory keeps
odometry-measured movement apart from S2's reported progress and supplies the BACKTRACK targets, including
alternative readings of the opening instruction.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import re
import time
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

from loopvln.geometry import pixel_bearing_rad, pixel_measurement
from loopvln.harness.panorama import compose_panorama
from loopvln.harness.route_memory import RouteMemory, words as route_words
from loopvln.harness.types import (
    ActionCall, Decision, EpisodeState, Event, ExecutionSegment, Observation, SegmentOutcome, SpatialRelation,
    TerminalContract, view_heading_deg,
)

TOOLS = ("ADVANCE", "SURVEY", "ARRIVE", "BACKTRACK")
CLIMB = "CLIMB"
_TOOL_ALIASES = {
    "ENTER": "ADVANCE", "ALIGN": "ADVANCE", "DELEGATE_TRANSIT": "ADVANCE", "GO_TO_PIXEL": "ADVANCE",
    "SCAN": "SURVEY", "SCAN_PANORAMA": "SURVEY", "REQUEST_MEMORY": "SURVEY",
}
_SURVEY_NAMES = {"SURVEY", "SCAN", "SCAN_PANORAMA", "REQUEST_MEMORY"}

# System 1 outputs and the primitives they drive.
_S1_ACTIONS = {"FORWARD": "STEP_FORWARD", "LEFT": "TURN_LEFT", "RIGHT": "TURN_RIGHT"}
_S1_ENDS = ("DONE", "LOST")
# Step monitor of the inner loop (paper Table A2).
_NO_MOTION_STEPS, _COLLISION_STEPS = 3, 4
_MIN_MOVE_M = 0.05
_ARRIVE_APPROACH_STEPS = 12
_ROUTE_INTERRUPTS = ("loop", "abandoned")
# Execution-report endings that count as "no progress" (S2 then reasons at full effort).
_NO_PROGRESS_ENDINGS = {"no_motion", "collisions", "oscillation"}
_FAILED_TERMINATIONS = {
    "collision", "stuck", "timeout", "unexpected_event", "environment_step_limit", "controller_stop", "target_too_close",
}
_ROUTE_FLOOR_CHANGE_M = 1.0
_CLIMB_BLOCKED_STEPS = 2
_CLIMB_MIN_STEP_M = 0.1
_SCAN_STEPS = 12
_STOP_RESERVE_STEPS = 2
_PLACE_RADIUS_M = 0.75
_REPORT_MIN_TRAVEL_M = 0.25
_DECISION_HISTORY = 8
# Backtracking along the walked path.
_BREADCRUMB_SPACING_M = 0.5
_BACKTRACK_HOP_M = 1.8
_BACKTRACK_TOLERANCE_M = 0.5
_BACKTRACK_NO_MOTION_M = 0.5
_BACKTRACK_BLOCK_RADIUS_M = 1.0
_CRUMB_LINK_M = 0.8
# Fallback move toward the most open panorama view.
_FRONTIER_MIN_M = 0.75
_FRONTIER_MAX_M = 2.0
_FRONTIER_MIN_CLEARANCE_M = 1.2
_FRONTIER_FAILED_RADIUS_M = 0.5
# Safeguard against decisions that leave the robot where it is.
_STALL_DECISIONS = 3
_STALL_TURNS = 3
_STALL_PLACE_M = 1.5
_STALL_MAX_ESCAPES = 4
# Stored panoramas attached to an S2 decision: two, or three after a failed or colliding segment or on a revisit.
_PANORAMAS_ROUTINE, _PANORAMAS_RECOVERY = 2, 3
_REVISIT_SCORE = 0.5

_LANDMARK_STOP_WORDS = {"the", "a", "an", "of", "to", "on", "in", "at", "near", "by", "with", "and", "toward", "towards", "into", "through"}
_INSTRUCTION_FILLER = {
    "you", "are", "in", "a", "an", "the", "and", "or", "to", "of", "on", "at", "out",
    "into", "from", "with", "your", "this", "that", "then", "walk", "turn", "left",
    "right", "forward", "around", "down", "up", "go", "going", "see", "look", "wait",
    "near", "beside", "next", "room", "area", "place", "through", "past", "until",
    "stop", "there", "here", "just", "slightly", "continue", "proceed", "make",
    "take", "head", "toward", "towards", "exit", "enter", "come", "came", "move",
    "moving", "facing", "face", "inside", "outside", "before", "after", "once",
    "when", "where", "which", "that", "will", "can", "should", "must",
}
_ROUTE_GENERIC = {
    "hallway", "hall", "door", "doors", "doorway", "entrance", "corridor",
    "passage", "room", "outdoor", "foyer", "closet", "bedroom", "bathroom",
    "kitchen", "living", "dining", "area", "archway", "bed",
}
_GENERIC_ROUTE_HEADS = {"area", "floor", "ground", "path", "space", "way"}


def _words(value: Any) -> set:
    return set(re.findall(r"[a-z0-9]+", str(value).lower()))


def _wrap_rad(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _json_object(raw: Optional[str]) -> Dict[str, Any]:
    if not raw:
        return {}
    decoder = json.JSONDecoder()
    for index, char in enumerate(raw):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(raw[index:])
            if isinstance(value, dict):
                return value
        except ValueError:
            continue
    return {}


def _is_generic_landmark(name: str) -> bool:
    tokens = re.findall(r"[a-z]+", str(name).lower())
    return bool(tokens) and all(tok in _ROUTE_GENERIC or tok in _INSTRUCTION_FILLER for tok in tokens)


def destination_landmarks(names: List[str]) -> List[str]:
    """Keep distinctive destination objects; drop route nouns unless they are all we have."""
    cleaned = [str(item).strip() for item in names if str(item).strip()]
    specific = [item for item in cleaned if not _is_generic_landmark(item)]
    if specific:
        return specific[:3]
    return cleaned[-1:] if cleaned else []


def landmarks_from_instruction(instruction: str) -> List[str]:
    """Destination objects from the instruction text when S2 names none."""
    sentences = [part.strip() for part in re.split(r"[.;]", instruction or "") if part.strip()]
    for blob in list(reversed(sentences)) + ([instruction] if instruction else []):
        kept: List[str] = []
        for token in re.findall(r"[A-Za-z][A-Za-z\-']{2,}", blob):
            low = token.lower()
            if low in _INSTRUCTION_FILLER or low in kept:
                continue
            kept.append(low)
        if kept:
            return destination_landmarks(kept[-3:])
    return []


def crumb_path(crumbs: List[Tuple[float, float]], here: Tuple[float, float], goal: Tuple[float, float],
               link_m: float = _CRUMB_LINK_M) -> List[Tuple[float, float]]:
    """Shortest way from ``here`` to ``goal`` over the walked path: breadcrumbs joined in walking order and wherever
    two lie within ``link_m`` (the trail crossing itself), so loops and dead ends are skipped."""
    nodes = [(float(c[0]), float(c[1])) for c in crumbs]
    if not nodes:
        return []
    count = len(nodes)
    edges: List[List[Tuple[int, float]]] = [[] for _ in range(count)]
    for i in range(count):
        for j in range(i + 1, count):
            d = math.hypot(nodes[i][0] - nodes[j][0], nodes[i][1] - nodes[j][1])
            if j == i + 1 or d <= link_m:
                edges[i].append((j, d))
                edges[j].append((i, d))
    source = min(range(count), key=lambda k: math.hypot(nodes[k][0] - here[0], nodes[k][1] - here[1]))
    target = min(range(count), key=lambda k: math.hypot(nodes[k][0] - goal[0], nodes[k][1] - goal[1]))
    best = {source: 0.0}
    previous: Dict[int, int] = {}
    queue = [(0.0, source)]
    while queue:
        cost, node = heapq.heappop(queue)
        if node == target:
            break
        if cost > best.get(node, float("inf")):
            continue
        for other, d in edges[node]:
            if cost + d < best.get(other, float("inf")):
                best[other] = cost + d
                previous[other] = node
                heapq.heappush(queue, (cost + d, other))
    path = [target]
    while path[-1] != source and path[-1] in previous:
        path.append(previous[path[-1]])
    return [nodes[k] for k in reversed(path)]


def segment_outcome(segment: ExecutionSegment) -> SegmentOutcome:
    """Displacement, heading change and collisions of a segment, from its first and last poses."""
    first = segment.steps[0] if segment.steps else None
    last = segment.steps[-1] if segment.steps else None
    displacement = yaw_change = None
    if first and last and first.observation_before and last.observation_after:
        before, after = first.observation_before.pose, last.observation_after.pose
        if before is not None and after is not None:
            displacement = math.sqrt((after.x - before.x) ** 2 + (after.z - before.z) ** 2)
            yaw_change = (after.yaw - before.yaw + math.pi) % (2.0 * math.pi) - math.pi
    metadata = dict(segment.metadata)
    return SegmentOutcome(
        termination=segment.termination,
        success=segment.success,
        displacement=displacement if displacement is not None else metadata.get("displacement"),
        yaw_change=yaw_change if yaw_change is not None else metadata.get("yaw_change"),
        collision_count=int(metadata.get("collision_count", 0)),
        metadata=metadata,
    )


class LoopVLNHarness:
    """Couples the System 2 outer loop with the System 1 inner loop for one episode at a time."""

    def __init__(
        self,
        environment: Any,
        executor: Any,
        system2: Any,
        system1: Any,
        config: Any,
        event_logger: Optional[Any] = None,
        max_episode_steps: Optional[int] = None,
    ) -> None:
        self.environment = environment
        self.executor = executor
        self.system2 = system2
        self.system1 = system1
        self.config = config
        self.event_logger = event_logger
        self.max_decisions = int(config.max_decisions)
        self.max_episode_steps = int(max_episode_steps) if max_episode_steps else None
        self._panorama_cache: List[Dict[str, Any]] = []
        self._remembered_scans: set = set()
        self._stored_panoramas: List[Dict[str, Any]] = []
        self._route: Optional[RouteMemory] = None
        self._route_expected = False
        self._active_episode: Optional[EpisodeState] = None

    # ------------------------------------------------------------------ outer reasoning loop

    def run_episode(self, episode_id: str, instruction: str, bootstrap: bool = True) -> EpisodeState:
        if hasattr(self.executor, "reset"):
            self.executor.reset()
        self._remembered_scans = set()
        self._panorama_cache = []
        self._stored_panoramas = []
        observation = self.environment.reset(episode_id=episode_id, instruction=instruction)
        if not instruction:
            instruction = str(getattr(self.environment, "instruction", ""))
        episode = EpisodeState(str(episode_id), instruction, last_observation=observation)
        self._active_episode = episode
        episode.metadata.update({
            "max_episode_steps": self.max_episode_steps, "breadcrumbs": [], "place_failures": [], "s1_calls": 0,
            "travelled_m": 0.0, "route_landmarks_commanded": [], "decision_poses": [],
        })
        self._record_breadcrumb(episode, self._observation_xz(observation), getattr(observation, "step", 0))
        self._route = RouteMemory(loop_min_walk_m=float(self.config.route_loop_min_walk_m),
                                  max_interrupts=int(self.config.route_max_interrupts))
        self._route_expected = False
        self._route_position(observation)
        self._emit("episode_started", {"instruction": instruction}, episode_id=episode.episode_id)
        if bootstrap and hasattr(self.environment, "bootstrap"):
            segment = self.environment.bootstrap()
            episode.last_segment = segment
            episode.segment_count += 1
            episode.environment_step += len(segment.steps)
            for step in segment.steps:
                self._record_step(step, segment.segment_id, "bootstrap", episode)
            self._save_view_assets()
            episode.metadata["start_views"] = dict(getattr(self.environment, "view_observations", {}) or {})
        terminal: Optional[TerminalContract] = None
        while episode.decision_count < self.max_decisions and not episode.done and not self.environment.is_done():
            observation = self.environment.observe()
            episode.last_observation = observation
            if hasattr(self.event_logger, "save_observation"):
                observation.assets.update(self.event_logger.save_observation(
                    "s2-decision-%04d" % (episode.decision_count + 1), observation,
                ) or {})
            if self._stop_at_budget(episode):
                break
            stall = self._stall_safeguard(episode, observation)
            if stall == "stopped":
                break
            if stall == "moved":
                continue
            panoramas = self._panorama_memory(episode, observation)
            available = self._available_tools(observation)
            self._opening_check(episode)
            self._refresh_route_card(episode, observation)
            decision = self._system2_decision(instruction, observation, panoramas, available, episode)
            episode.metadata.pop("execution_report", None)
            episode.metadata.pop("route_interrupt", None)
            payload = _json_object(decision.raw_response)
            if decision.action.name == "BACKTRACK":
                decision = self._backtrack_decision(decision, episode)
            if decision.action.arguments.get("_fallback"):
                decision = Decision(
                    ActionCall("ADVANCE", {**self._fallback_advance(episode, terminal), "_short": True}), decision.reason,
                    decision.task_progress, decision.progress_stage, list(decision.visual_evidence), decision.source,
                    decision.raw_response, list(decision.validation_errors),
                )
            self._note_decision(episode, observation, decision, payload)
            if episode.decision_count == 0:
                self._note_openings(episode, observation, decision, payload)
            episode.decision_count += 1
            decision_id = "s2-decision-%04d" % episode.decision_count
            episode.metadata["active_decision_id"] = decision_id
            self._emit("s2_decision", {
                **self._decision_payload(decision),
                "step": getattr(observation, "step", None),
                "eval_distance_to_goal": self._diagnostic_distance(),
            }, episode_id=episode.episode_id, decision_id=decision_id)
            self._log_decision(decision_id, observation, decision, panoramas, available)
            if terminal is None:
                terminal = self._terminal_contract(instruction, decision)
                terminal.disambiguators = self._required_route_landmarks(episode, asdict(terminal))
                episode.metadata["terminal_contract"] = asdict(terminal)
            name = decision.action.name
            if name == "ADVANCE":
                self._advance(episode, decision)
            elif name == "SURVEY":
                if not self._restore_cached_panorama(episode):
                    self._execute_segment(episode, ActionCall("SCAN_PANORAMA"))
                    self._save_view_assets()
            elif name == "FRONTIER":
                self._frontier_move(episode)
            elif name == CLIMB:
                self._climb(episode, observation, self._decision_heading(observation, decision.action.arguments))
            elif name == "BACKTRACK":
                self._backtrack(episode, decision.action.arguments)
            elif name == "ARRIVE" and self._arrive(episode, terminal, decision):
                self._commit_stop(episode)
                break
        if not episode.done and not self.environment.is_done():
            self._stop_at_budget(episode, reason="decision_cap")
        episode.done = episode.done or self.environment.is_done()
        episode.last_observation = self.environment.observe()
        episode.metadata["metrics"] = self.environment.get_metrics()
        total_s2 = episode.decision_count + int(episode.metadata.get("s2_retry_calls", 0))
        episode.metadata["total_system2_calls"] = total_s2
        self._emit("episode_finished", {
            "metrics": episode.metadata["metrics"],
            "decisions": episode.decision_count,
            "total_system2_calls": total_s2,
            "s1_calls": int(episode.metadata.get("s1_calls", 0)),
            "budget_stop": episode.metadata.get("budget_stop"),
            "route": self._route.stats(),
        }, episode_id=episode.episode_id)
        if hasattr(self.event_logger, "flush_trajectory"):
            self.event_logger.flush_trajectory()
        self._active_episode = None
        return episode

    def _available_tools(self, observation: Any) -> List[str]:
        """The tools S2 may call now: SURVEY only without a panorama of this pose, BACKTRACK only with a listed
        target, CLIMB only where a climb has not already failed."""
        tools = [name for name in TOOLS if not (name == "SURVEY" and getattr(observation, "metadata", {}).get("has_panorama"))]
        episode = self._active_episode
        if episode is not None and not self._route_targets(episode, observation):
            tools = [name for name in tools if name != "BACKTRACK"]
        if self.config.climb and (episode is None or not self._climb_blocked_here(episode, observation)):
            tools = tools + [CLIMB]
        return tools

    def _decision_kind(self, episode: EpisodeState) -> str:
        if episode.decision_count == 0:
            return "plan"
        report = episode.metadata.get("execution_report") or {}
        if report.get("reason") in _NO_PROGRESS_ENDINGS or episode.metadata.get("harness_feedback"):
            return "recover"
        return "routine"

    def _reasoning_options(self, episode: EpisodeState, kind: str) -> Dict[str, Any]:
        """Full reasoning for planning and recovery decisions while the episode's budget lasts; routine effort otherwise."""
        reasoning = self.system2.reasoning
        used = int(episode.metadata.get("s2_reasoning_calls", 0))
        if kind in ("plan", "recover") and used < int(reasoning["max_calls"]):
            episode.metadata["s2_reasoning_calls"] = used + 1
            return {
                "kind": kind, "thinking": "enabled", "max_tokens": int(reasoning["max_tokens"]),
                "reasoning_effort": reasoning["effort"], "timeout": float(reasoning["timeout"]),
            }
        return {"kind": kind, "thinking": "disabled"}

    def _call_system2(self, instruction: str, observation: Any, panoramas: List[Dict[str, Any]], available: List[str],
                      episode: EpisodeState, options: Dict[str, Any]) -> Decision:
        started = time.perf_counter()
        decision = None
        error = None
        try:
            decision = self.system2.decide(instruction, observation, panoramas, available, episode, options=options)
            return decision
        except Exception as exc:
            error = type(exc).__name__
            raise
        finally:
            call = (getattr(self.system2, "last_call", None) or {}) if decision is not None else {}
            self._emit("s2_call", {
                "latency_seconds": time.perf_counter() - started, "api_latency_seconds": call.get("latency_seconds"),
                "model": call.get("model"), "reasoning_effort": call.get("reasoning_effort"),
                "decision_class": options.get("kind"), "usage": call.get("usage"), "error_type": error,
                "action": None if decision is None else {"name": decision.action.name, "arguments": dict(decision.action.arguments)},
                "reason": None if decision is None else decision.reason,
            }, episode_id=episode.episode_id)

    def _system2_decision(self, instruction: str, observation: Any, panoramas: List[Dict[str, Any]], available: List[str],
                          episode: EpisodeState) -> Decision:
        """One S2 decision. An unavailable tool or an ADVANCE that already failed here gets an explanatory notice and
        one retry; a second such answer is replaced by a harness recovery move."""
        options = self._reasoning_options(episode, self._decision_kind(episode))
        raw = self._call_system2(instruction, observation, panoramas, available, episode, options)
        episode.metadata.pop("harness_feedback", None)
        decision = self._check_tool_call(raw, available)
        notice = self._retry_notice(raw, decision, episode, observation, available)
        if notice is None:
            return decision
        episode.metadata["harness_feedback"] = notice["text"]
        episode.metadata["s2_retry_calls"] = int(episode.metadata.get("s2_retry_calls", 0)) + 1
        self._emit("s2_retry", {
            "kind": notice["kind"], "first_action": raw.action.name, "first_arguments": dict(raw.action.arguments or {}),
        }, episode_id=episode.episode_id)
        options = self._reasoning_options(episode, "recover")
        raw = self._call_system2(instruction, observation, panoramas, available, episode, options)
        episode.metadata.pop("harness_feedback", None)
        decision = self._check_tool_call(raw, available)
        again = self._retry_notice(raw, decision, episode, observation, available)
        if again is not None:
            return self._forced_recovery(decision, episode, observation, again["kind"])
        return decision

    def _check_tool_call(self, decision: Decision, available: List[str]) -> Decision:
        """Keep each tool's arguments; an unknown or unavailable tool becomes SURVEY, or a short ADVANCE when SURVEY is
        not available either."""
        allowed = set(available)
        name = _TOOL_ALIASES.get(decision.action.name, decision.action.name)
        arguments = {key: value for key, value in dict(decision.action.arguments or {}).items()
                     if key in ("landmark", "view_id", "instruction")}
        errors: List[str] = []
        pixel = self._valid_s2_pixel(decision.action.arguments)
        if name != decision.action.name:
            errors.append("aliased_action:%s" % decision.action.name)
        if name not in allowed:
            errors.append("action_not_available:%s" % name)
        elif name == "ADVANCE" and not str(arguments.get("landmark") or "").strip():
            errors.append("invalid_landmark")
        elif name == "ARRIVE" and pixel is not None:
            arguments = {}
        elif name == CLIMB:
            arguments = {key: value for key, value in arguments.items() if key == "view_id"}
        elif name == "BACKTRACK":
            target = (decision.action.arguments or {}).get("target")
            arguments = {"target": str(target).strip()} if target is not None else {}
            pixel = None
        elif name != "ADVANCE":
            arguments = {}
            pixel = None
        if pixel is not None and name in ("ADVANCE", "ARRIVE", CLIMB) and "action_not_available:%s" % name not in errors:
            arguments.update(pixel)
        if any(item.startswith(("action_not_available", "invalid_landmark")) for item in errors):
            name, arguments = ("SURVEY", {}) if "SURVEY" in allowed else ("ADVANCE", {"_fallback": True})
        return Decision(
            ActionCall(name, arguments), decision.reason, decision.task_progress, decision.progress_stage,
            list(decision.visual_evidence), decision.source, decision.raw_response,
            list(decision.validation_errors) + [item for item in errors if item not in decision.validation_errors],
        )

    def _retry_notice(self, raw: Decision, decision: Decision, episode: EpisodeState, observation: Any,
                      available: List[str]) -> Optional[Dict[str, Any]]:
        if raw.action.name in _SURVEY_NAMES and "SURVEY" not in available:
            views = sorted((getattr(self.environment, "view_observations", {}) or {}).keys())
            return {"kind": "unavailable_survey", "text": (
                "SURVEY is not available: the four-view panorama of this exact pose is already attached (%s). "
                "Choose ADVANCE toward a landmark visible in one of those views and give its view_id, or ARRIVE, or BACKTRACK."
                % ", ".join(views)
            )}
        if decision.action.name == "ADVANCE":
            local, same = self._place_matches(episode, observation, decision.action.arguments.get("landmark"))
            if len(same) >= 2 or len(local) >= 3:
                failed = sorted({str(item.get("landmark")) for item in local})
                return {"kind": "repeat", "text": (
                    "Harness feedback: at this exact place System 1 already returned %d time(s) without moving "
                    "(reasons: %s). Landmarks that failed here: %s. Do not ADVANCE toward any of them again from this place. "
                    "Choose a different landmark or panorama view_id that leads elsewhere, SURVEY if no panorama is attached, or BACKTRACK."
                    % (len(local), ", ".join(sorted({str(item.get("reason")) for item in local})), "; ".join(failed))
                )}
        return None

    def _forced_recovery(self, decision: Decision, episode: EpisodeState, observation: Any, kind: str) -> Decision:
        episode.metadata["forced_recoveries"] = int(episode.metadata.get("forced_recoveries", 0)) + 1
        if kind == "repeat" and self._backtrack_target(episode, observation) is not None:
            return self._backtrack_decision(Decision(
                ActionCall("BACKTRACK"), "Recovery rule (%s) selected BACKTRACK; model suggested %s. %s" %
                (kind, decision.action.name, decision.reason), decision.task_progress, decision.progress_stage,
                list(decision.visual_evidence), "harness_recovery", decision.raw_response,
                list(decision.validation_errors) + ["forced_backtrack:%s" % kind],
            ), episode)
        return self._fallback_tool(decision, observation, "forced_change:%s" % kind)

    def _fallback_tool(self, decision: Decision, observation: Any, error: str) -> Decision:
        """An impossible intent becomes an observation or a frontier move, never blind forward motion."""
        has_panorama = bool(getattr(observation, "metadata", {}).get("has_panorama"))
        episode = self._active_episode
        frontier_failed = episode is not None and self._frontier_failed_here(episode, observation)
        name = "FRONTIER" if has_panorama and not frontier_failed else "SURVEY"
        return Decision(
            ActionCall(name, {}), "Recovery rule (%s) selected %s; model suggested %s. %s" %
            (error, name, decision.action.name, decision.reason), decision.task_progress, decision.progress_stage,
            list(decision.visual_evidence), "harness_recovery", decision.raw_response, list(decision.validation_errors) + [error],
        )

    def _fallback_advance(self, episode: EpisodeState, terminal: Optional[TerminalContract]) -> Dict[str, Any]:
        commanded = list(episode.metadata.get("route_landmarks_commanded") or [])
        if commanded:
            return {"landmark": commanded[-1]}
        if terminal is not None and terminal.terminal_anchors:
            return {"landmark": terminal.terminal_anchors[0]}
        return {"landmark": "open floor ahead"}

    def _note_decision(self, episode: EpisodeState, observation: Any, decision: Decision, payload: Dict[str, Any]) -> None:
        """Record the commanded landmark and the decision pose, and give the decision to the route memory."""
        landmark = str((decision.action.arguments or {}).get("landmark") or "").strip()
        if landmark:
            commanded = episode.metadata.setdefault("route_landmarks_commanded", [])
            if landmark.lower() not in {str(item).lower() for item in commanded}:
                commanded.append(landmark)
        poses = episode.metadata.setdefault("decision_poses", [])
        poses.append(self._observation_xz(observation))
        del poses[:-_DECISION_HISTORY]
        terminal = episode.metadata.get("terminal_contract") or payload.get("terminal_contract") or {}
        anchors = terminal.get("terminal_anchors") if isinstance(terminal, dict) else None
        terminal_words = set()
        for anchor in anchors or []:
            terminal_words |= route_words(anchor)
        self._route.note_decision(
            self._observation_xz(observation), int(getattr(observation, "step", 0) or 0), decision.action.name,
            dict(decision.action.arguments or {}), payload.get("current_step"), list(decision.visual_evidence or []),
            terminal_words, str(decision.progress_stage or ""),
        )

    # ------------------------------------------------------------------ terminal condition

    @staticmethod
    def _terminal_contract(instruction: str, decision: Decision) -> TerminalContract:
        payload = _json_object(decision.raw_response).get("terminal_contract", {})
        payload = payload if isinstance(payload, dict) else {}
        anchors = payload.get("terminal_anchors")
        if not isinstance(anchors, list) or not anchors:
            anchors = landmarks_from_instruction(instruction)
        relation = str(payload.get("spatial_relation", "near")).lower()
        try:
            spatial_relation = SpatialRelation(relation)
        except ValueError:
            spatial_relation = SpatialRelation.NEAR
        final_clause = str(payload.get("final_instruction_clause", "")).strip()
        if not final_clause:
            clauses = [part.strip() for part in re.split(r"[.;]", instruction) if part.strip()]
            final_clause = clauses[-1] if clauses else instruction
        anchors = [str(item) for item in anchors if str(item).strip()][:3]
        lowered = [item.strip().lower() for item in anchors]
        return TerminalContract(
            final_instruction_clause=final_clause,
            preceding_milestone=str(payload.get("preceding_milestone", "")),
            terminal_anchors=[anchor for anchor, key in zip(anchors, lowered) if not any(key != other and key in other for other in lowered)],
            spatial_relation=spatial_relation,
            disambiguators=[str(item) for item in payload.get("disambiguators", []) if str(item).strip()] if isinstance(payload.get("disambiguators", []), list) else [],
            completion_predicate=str(payload.get("completion_predicate", "")) or f"Satisfy: {final_clause}",
        )

    @staticmethod
    def _required_route_landmarks(episode: EpisodeState, terminal: Dict[str, Any]) -> List[str]:
        """Named route landmarks before the final clause that the instruction itself mentions."""
        instruction_words = set(re.findall(r"[a-z0-9]+", episode.instruction.lower()))
        final_words = set(re.findall(r"[a-z0-9]+", str(terminal.get("final_instruction_clause", "")).lower()))
        required = terminal.get("disambiguators", [])

        def generic(value: Any) -> bool:
            tokens = re.findall(r"[a-z0-9]+", str(value).lower())
            return bool(tokens) and tokens[-1] in _GENERIC_ROUTE_HEADS

        return [
            str(item).strip().lower() for item in required
            if str(item).strip() and not generic(item)
            and set(re.findall(r"[a-z0-9]+", str(item).lower())) <= instruction_words
            and not set(re.findall(r"[a-z0-9]+", str(item).lower())) <= final_words
        ] if isinstance(required, list) else []

    # ------------------------------------------------------------------ ADVANCE: inner execution loop

    def _advance(self, episode: EpisodeState, decision: Decision) -> None:
        """S2's sub-instruction (its pixel drawn on the reference view) goes to System 1 until the inner loop returns."""
        arguments = dict(decision.action.arguments or {})
        landmark = str(arguments.get("landmark") or "").strip()
        text = str(arguments.get("instruction") or "").strip()
        if not text:
            text = ("Go to the %s and stop there." % landmark) if landmark else "Walk ahead along the open path."
            episode.metadata["s1_text_fallbacks"] = int(episode.metadata.get("s1_text_fallbacks", 0)) + 1
        view_id = arguments.get("view_id") or "current"
        anchor_uv = (int(arguments["x"]), int(arguments["y"])) if arguments.get("x") is not None and arguments.get("y") is not None else None
        eval_distance_start = self._diagnostic_distance()
        outcome = self._inner_loop(episode, text, self._reference_view(view_id), anchor_uv, int(self.config.advance_max_steps))
        end = self.environment.observe()
        self._route.note_walk_end(self._observation_xz(end), int(getattr(end, "step", 0) or 0), outcome["reason"], outcome["travelled"])
        if outcome["reason"] in _ROUTE_INTERRUPTS and episode.metadata.get("route_interrupt"):
            self._add_feedback(episode, "System 1 stopped early: " + self._route.interrupt_text(episode.metadata["route_interrupt"]))
        self._execution_report(episode, arguments.get("view_id"), landmark, outcome, eval_distance_start)

    def _inner_loop(self, episode: EpisodeState, text: str, reference: Tuple[Any, Optional[float]],
                    anchor_uv: Optional[Tuple[int, int]], max_steps: int, interrupts: bool = True) -> Dict[str, Any]:
        """System 1 carries out one sub-instruction with primitive actions, one model call per chunk.

        Ends at DONE / LOST, after max_steps actions, when FORWARD stops moving or keeps colliding, on left-right
        oscillation, at the step budget, on a model error, or (not during an ARRIVE approach) when the route memory
        interrupts the walk: a loop or an abandoned branch.
        """
        from loopvln.system1.inputs import progress_text, side_of

        steps = calls = no_motion = collisions = 0
        forward_moves = net_turns = 0
        travelled = 0.0
        history: List[Any] = []
        actions: List[str] = []
        pending: List[str] = []
        reason = "budget"
        while True:
            if self.environment.is_done():
                reason = "environment_done"
                break
            if self._budget_spent():
                reason = "step_cap"
                break
            if steps >= max_steps:
                reason = "budget"
                break
            observation = self.environment.observe()
            episode.last_observation = observation
            if not pending:
                try:
                    reference_rgb, reference_yaw = reference
                    extra: Dict[str, Any] = {}
                    yaw = getattr(getattr(observation, "pose", None), "yaw", None)
                    if reference_yaw is not None and yaw is not None:
                        extra["issue_side"] = side_of(math.degrees(float(reference_yaw) - float(yaw)))
                    extra["progress"] = progress_text(forward_moves, net_turns)
                    prepare = getattr(self.system1, "prepare_policy_context", None)
                    if callable(prepare):
                        prepare(forward_moves, net_turns, max_steps - steps, False)
                    started = time.perf_counter()
                    reply = self.system1.predict_chunk(text, reference_rgb, anchor_uv, history, getattr(observation, "rgb", None), **extra)
                    seconds = time.perf_counter() - started
                except Exception as exc:
                    self._emit("s1_error", {"error": repr(exc)}, episode_id=episode.episode_id)
                    reason = "s1_error"
                    break
                calls += 1
                pending = [a for a in (reply.get("actions") or []) if a in _S1_ACTIONS or a in _S1_ENDS] or ["FORWARD"]
                self._emit("s1_chunk", {
                    "latency_seconds": (reply.get("prefetch") or {}).get("inference_seconds", seconds),
                    "wait_seconds": seconds, "prefetch": reply.get("prefetch"),
                    "text": text, "reply": reply.get("reply"), "actions": list(pending), "anchor": anchor_uv,
                    "step": int(getattr(observation, "step", 0) or 0),
                    **({"usage": reply["usage"], "model": reply.get("model")} if reply.get("usage") else {}),
                }, episode_id=episode.episode_id)
            name = pending.pop(0)
            if name in _S1_ENDS:
                reason = name.lower()
                break
            history = (history + [getattr(observation, "rgb", None)])[-3:]
            primitive = _S1_ACTIONS[name]
            segment, outcome = self._execute_segment(episode, ActionCall(primitive))
            steps += 1
            actions.append(primitive)
            displacement = max(0.0, float(getattr(outcome, "displacement", 0.0) or 0.0))
            travelled += displacement
            execution = dict(getattr(segment, "metadata", None) or {})
            if execution.get("policy_halt"):
                reason = "collisions" if execution.get("blocked") else "no_motion"
                self._emit("s1_execution_halt", {
                    "reason": execution.get("reason") or segment.termination,
                    "cancelled_actions": list(pending), "moved_m": displacement, "step": self._current_step(),
                }, episode_id=episode.episode_id)
                pending.clear()
                break
            net_turns += (name == "LEFT") - (name == "RIGHT")
            if name == "FORWARD":
                collided = int(getattr(outcome, "collision_count", 0) or 0) > 0 or getattr(segment, "termination", None) == "stuck"
                forward_moves += not collided
                collisions = collisions + 1 if collided else 0
                no_motion = no_motion + 1 if displacement < _MIN_MOVE_M else 0
                if no_motion >= _NO_MOTION_STEPS:
                    reason = "no_motion"
                    break
                if collisions >= _COLLISION_STEPS:
                    reason = "collisions"
                    break
            if self._oscillating(actions):
                reason = "oscillation"
                break
            hit = self._route.interrupt() if interrupts else None
            if hit is not None:
                reason = hit["reason"]
                episode.metadata["route_interrupt"] = dict(hit)
                self._emit("route_interrupt", {**hit, "step": self._current_step(), "text": text}, episode_id=episode.episode_id)
                break
        return {"reason": reason, "steps": steps, "calls": calls, "travelled": travelled, "actions": actions}

    @staticmethod
    def _oscillating(actions: List[str]) -> bool:
        last = actions[-4:]
        return (
            len(last) == 4
            and all(item in ("TURN_LEFT", "TURN_RIGHT") for item in last)
            and all(last[index] != last[index + 1] for index in range(3))
        )

    def _reference_view(self, view_id: Any) -> Tuple[Any, Optional[float]]:
        """RGB and body yaw of the view a sub-instruction refers to ("current" or a held panorama view); the current
        view otherwise."""
        view_id = str(view_id or "current")
        view = None if view_id == "current" else (getattr(self.environment, "view_observations", {}) or {}).get(view_id)
        chosen = view if view is not None else self.environment.observe()
        return getattr(chosen, "rgb", None), getattr(getattr(chosen, "pose", None), "yaw", None)

    def _execution_report(self, episode: EpisodeState, view_id: Any, landmark: str, outcome: Dict[str, Any],
                          eval_distance_start: Optional[float]) -> None:
        """Why System 1 returned control: the LAST SYSTEM 1 REPORT S2 reads next, and the place-failure record."""
        end = self.environment.observe()
        end_xz = self._observation_xz(end)
        reason, travelled = outcome["reason"], outcome["travelled"]
        previous = (episode.metadata.get("execution_reports") or [{}])[-1]
        previous_xz = previous.get("xz")
        stayed = (
            travelled < _REPORT_MIN_TRAVEL_M and previous_xz is not None and end_xz is not None
            and math.hypot(end_xz[0] - previous_xz[0], end_xz[1] - previous_xz[1]) < _REPORT_MIN_TRAVEL_M
        )
        repeat = (
            int(previous.get("repeat", 1)) + 1
            if previous.get("reason") == reason and previous.get("landmark") == landmark and stayed
            else 1
        )
        report = {
            "reason": reason, "landmark": landmark, "view_id": view_id, "steps": outcome["steps"], "s1_calls": outcome["calls"],
            "travelled_m": travelled, "repeat": repeat, "actions": outcome["actions"][-8:],
            "step": int(getattr(end, "step", 0) or 0),
            "xz": None if end_xz is None else [float(end_xz[0]), float(end_xz[1])],
        }
        episode.metadata["execution_report"] = report
        episode.metadata["s1_calls"] = int(episode.metadata.get("s1_calls", 0)) + outcome["calls"]
        episode.metadata.setdefault("execution_reports", []).append(report)
        self._note_place_failure(episode, report, getattr(getattr(end, "pose", None), "yaw", None))
        self._emit("execution_report", {
            **report, "eval_distance_start": eval_distance_start, "eval_distance_end": self._diagnostic_distance(),
        }, episode_id=episode.episode_id)

    def _note_place_failure(self, episode: EpisodeState, report: Dict[str, Any], yaw: Optional[float]) -> None:
        if (
            report.get("reason") not in _NO_PROGRESS_ENDINGS | {"budget"}
            or float(report.get("travelled_m") or 0.0) >= _REPORT_MIN_TRAVEL_M
            or report.get("xz") is None
        ):
            return
        episode.metadata.setdefault("place_failures", []).append({
            "xz": list(report["xz"]), "landmark": report.get("landmark"),
            "words": sorted(_words(report.get("landmark")) - _LANDMARK_STOP_WORDS),
            "reason": report.get("reason"), "yaw": yaw,
        })

    def _place_matches(self, episode: EpisodeState, observation: Any, landmark: Any) -> tuple:
        here = self._observation_xz(observation)
        if here is None:
            return [], []
        local = [
            item for item in episode.metadata.get("place_failures") or []
            if math.hypot(item["xz"][0] - here[0], item["xz"][1] - here[1]) <= _PLACE_RADIUS_M
        ]
        landmark_words = _words(landmark) - _LANDMARK_STOP_WORDS
        same = [
            item for item in local
            if landmark_words and item["words"]
            and len(landmark_words & set(item["words"])) / float(min(len(landmark_words), len(item["words"]))) >= 0.5
        ]
        return local, same

    # ------------------------------------------------------------------ ARRIVE, SURVEY and CLIMB

    def _arrive(self, episode: EpisodeState, terminal: Optional[TerminalContract], decision: Decision) -> bool:
        """With a pixel, System 1 first walks toward it (the final clause as its sub-instruction) for a bounded number of
        actions, without route interrupts; S2 alone commits the stop."""
        clause = str(getattr(terminal, "final_instruction_clause", "") or "").strip() or "Stop at the final place of the instruction."
        pixel = self._valid_s2_pixel(decision.action.arguments)
        if pixel is not None:
            approach = self._inner_loop(episode, clause, self._reference_view(pixel["view_id"]), (pixel["x"], pixel["y"]),
                                        _ARRIVE_APPROACH_STEPS, interrupts=False)
            episode.metadata["s1_calls"] = int(episode.metadata.get("s1_calls", 0)) + approach["calls"]
            self._emit("arrive_approach", {k: v for k, v in approach.items() if k != "actions"}, episode_id=episode.episode_id)
        return True

    def _commit_stop(self, episode: EpisodeState) -> None:
        self._execute_segment(episode, ActionCall("STOP"))
        episode.done = True
        episode.metadata["arrived"] = True
        self._emit("arrive", {"step": self._current_step()}, episode_id=episode.episode_id,
                   decision_id=episode.metadata.get("active_decision_id"))

    def _restore_cached_panorama(self, episode: EpisodeState) -> bool:
        """A panorama taken within the reuse radius is attached again: each view keeps its own capture pose, so it costs
        no steps."""
        radius = float(self.config.survey_reuse_radius_m)
        restore = getattr(self.environment, "restore_panorama", None)
        here = self._observation_xz(self.environment.observe())
        if radius <= 0 or not callable(restore) or here is None:
            return False
        nearby = [item for item in self._panorama_cache if math.hypot(item["xz"][0] - here[0], item["xz"][1] - here[1]) <= radius]
        if not nearby:
            return False
        restore(nearby[-1]["views"])
        episode.metadata["survey_cache_hits"] = int(episode.metadata.get("survey_cache_hits", 0)) + 1
        self._emit("survey_cache_hit", {
            "scan_id": nearby[-1]["scan_id"], "distance_m": math.hypot(nearby[-1]["xz"][0] - here[0], nearby[-1]["xz"][1] - here[1]),
        }, episode_id=episode.episode_id)
        return True

    def _climb(self, episode: EpisodeState, observation: Any, heading: Optional[float]) -> None:
        """Face the staircase S2 pointed at and walk straight along it; the navmesh carries the robot between floors."""
        pose = getattr(observation, "pose", None)
        turns = 0
        if heading is not None and pose is not None:
            relative = (heading - float(pose.yaw) + math.pi) % (2.0 * math.pi) - math.pi
            turn = "TURN_LEFT" if relative > 0 else "TURN_RIGHT"
            for _ in range(int(round(abs(math.degrees(relative)) / 30.0))):
                if self.environment.is_done() or self._budget_spent():
                    break
                self._execute_segment(episode, ActionCall(turn))
                turns += 1
        steps = blocked = 0
        moved = 0.0
        reason = "max_steps"
        while steps < int(self.config.climb_max_steps):
            if self.environment.is_done() or self._budget_spent():
                reason = "budget"
                break
            _, outcome = self._execute_segment(episode, ActionCall("STEP_FORWARD"))
            steps += 1
            displacement = max(0.0, float(outcome.displacement or 0.0))
            moved += displacement
            blocked = blocked + 1 if displacement < _CLIMB_MIN_STEP_M else 0
            if blocked >= _CLIMB_BLOCKED_STEPS:
                reason = "blocked"
                break
        here = self._observation_xz(observation)
        if moved < _BACKTRACK_NO_MOTION_M and here is not None:
            episode.metadata.setdefault("climb_failed_xz", []).append([here[0], here[1]])
        result = {"turns": turns, "steps": steps, "moved_m": moved, "reason": reason}
        episode.metadata["climb_count"] = int(episode.metadata.get("climb_count", 0)) + 1
        episode.metadata["harness_feedback"] = (
            "CLIMB turned %d times and walked %d steps (%.1f m) straight along the stairs; it stopped because %s. "
            "The current image shows where the robot is now: continue with the next instruction step, or CLIMB "
            "again if the same staircase continues." % (turns, steps, moved, {
                "blocked": "the way ahead was blocked (end of the stairs or a wall)",
                "max_steps": "it reached the %d-step limit" % int(self.config.climb_max_steps),
                "budget": "the step budget is nearly spent",
            }[reason])
        )
        self._emit("stair_climb", result, episode_id=episode.episode_id)
        if moved >= _ROUTE_FLOOR_CHANGE_M:
            self._route.note_floor_change()
            self._route_position(self.environment.observe())

    def _climb_blocked_here(self, episode: EpisodeState, observation: Any) -> bool:
        here = self._observation_xz(observation)
        return here is not None and any(
            math.hypot(point[0] - here[0], point[1] - here[1]) <= _PLACE_RADIUS_M
            for point in episode.metadata.get("climb_failed_xz") or []
        )

    # ------------------------------------------------------------------ panoramas held for S2

    def _save_view_assets(self) -> None:
        """Save the views of a new panorama and keep its 2x2 composite as a stored panorama for later decisions."""
        views = getattr(self.environment, "view_observations", {}) or {}
        if hasattr(self.event_logger, "save_observation"):
            for view_id, view in views.items():
                self.event_logger.save_observation(str(view_id), view, force=True)
        episode = self._active_episode
        scan_ids = sorted({str(view_id).rsplit("-view-", 1)[0] for view_id in views})
        if episode is None or not scan_ids or scan_ids[-1] in self._remembered_scans:
            return
        here = self._observation_xz(self.environment.observe())
        if here is not None:
            self._panorama_cache.append({"xz": here, "views": dict(views), "scan_id": scan_ids[-1]})
            del self._panorama_cache[:-12]
        composite = compose_panorama(views)
        if composite is None or not hasattr(self.event_logger, "save_observation"):
            return
        self._remembered_scans.add(scan_ids[-1])
        observation = self.environment.observe()
        step = int(getattr(observation, "step", 0) or 0)
        refs = self.event_logger.save_observation("memory-panorama_composite-%04d" % step, Observation(step=step, rgb=composite), force=True) or {}
        if not refs.get("rgb"):
            return
        pose = getattr(observation, "pose", None)
        self._stored_panoramas.append({
            "item_id": "memory-%06d" % (len(self._stored_panoramas) + 1), "step": step, "scan_id": scan_ids[-1],
            "pose": None if pose is None else {"x": pose.x, "z": pose.z, "yaw": pose.yaw}, "asset": refs["rgb"],
        })

    def _panorama_memory(self, episode: EpisodeState, observation: Any) -> List[Dict[str, Any]]:
        """Newest stored panoramas for this decision: three after a failed or colliding segment or at a revisited
        place, two otherwise."""
        previous = episode.last_outcome
        failure = bool(previous and (not previous.success or previous.termination in _FAILED_TERMINATIONS))
        collided = bool(previous and int(previous.collision_count) > 0)
        revisit = observation.metadata.get("revisit_score")
        recovering = failure or collided or (revisit is not None and revisit >= _REVISIT_SCORE)
        newest = sorted(self._stored_panoramas, key=lambda item: (item["step"], item["item_id"]), reverse=True)
        return newest[:_PANORAMAS_RECOVERY if recovering else _PANORAMAS_ROUTINE]

    # ------------------------------------------------------------------ route memory and BACKTRACK

    def _route_position(self, observation: Any) -> None:
        if self._route is not None and observation is not None:
            self._route.note_position(self._observation_xz(observation), int(getattr(observation, "step", 0) or 0),
                                      expected=bool(self._route_expected))

    def _route_targets(self, episode: EpisodeState, observation: Any) -> List[Dict[str, Any]]:
        if self._route is None:
            return []
        return self._route.targets(self._observation_xz(observation), float(self.config.backtrack_max_m),
                                   openings=self._openings_allowed(episode))

    def _refresh_route_card(self, episode: EpisodeState, observation: Any) -> None:
        targets = self._route_targets(episode, observation)
        episode.metadata["route_card"] = self._route.card(self._observation_xz(observation))
        episode.metadata["route_targets"] = targets
        episode.metadata["route_targets_line"] = self._route.targets_line(targets)

    def _backtrack_decision(self, decision: Decision, episode: EpisodeState) -> Decision:
        """BACKTRACK to the listed target S2 named; an unknown id takes the first listed target."""
        observation = self.environment.observe()
        targets = self._route_targets(episode, observation)
        if not targets:
            return self._fallback_tool(decision, observation, "backtrack_unavailable:no_target")
        wanted = str((decision.action.arguments or {}).get("target") or "").strip().upper()
        chosen = next((item for item in targets if item["id"].upper() == wanted), None)
        errors = list(decision.validation_errors)
        if chosen is None:
            chosen = targets[0]
            errors.append("unknown_backtrack_target:%s" % (wanted or "none"))
        return Decision(
            ActionCall("BACKTRACK", {
                "_target_xz": list(chosen["xz"]), "_target_kind": "%s (P%d)" % (chosen["id"], chosen["pid"]),
                "_target_pid": int(chosen["pid"]), "target": chosen["id"],
                **({"_opening": chosen["opening"]} if chosen.get("opening") else {}),
            }),
            decision.reason, decision.task_progress, decision.progress_stage, list(decision.visual_evidence),
            decision.source, decision.raw_response, errors,
        )

    def _backtrack(self, episode: EpisodeState, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if arguments.get("_opening"):
            return self._opening_return(episode, arguments)
        walked_start = self._route.backtrack_start()
        self._route_expected = True
        try:
            result = self._retrace(episode, arguments["_target_xz"], str(arguments.get("_target_kind") or "waypoint"))
        finally:
            self._route_expected = False
        self._route.note_backtrack(int(arguments["_target_pid"]), walked_start, bool(result.get("reached")),
                                   self._current_step(), float(result.get("moved_m") or 0.0))
        return result

    def _openings_allowed(self, episode: EpisodeState) -> bool:
        if self._route is None:
            return False
        if int(episode.metadata.get("opening_returns", 0)) >= int(self.config.opening_max_returns):
            return False
        return not self.max_episode_steps or self.max_episode_steps - self._current_step() >= int(self.config.opening_min_steps_left)

    def _note_openings(self, episode: EpisodeState, observation: Any, decision: Decision, payload: Any) -> None:
        """S2's readings of the opening from its first decision; O1 is the ADVANCE it issued."""
        from loopvln.system2.client import SENSOR_HEIGHT, SENSOR_WIDTH, frame_to_sensor

        items: List[Dict[str, Any]] = []
        frame = getattr(self.system2, "pixel_frame", "pixels")
        for item in (payload.get("opening_readings") if isinstance(payload, dict) else None) or []:
            if not isinstance(item, dict) or not item.get("view_id"):
                continue
            x, y = frame_to_sensor(item.get("x"), SENSOR_WIDTH, frame), frame_to_sensor(item.get("y"), SENSOR_HEIGHT, frame)
            items.append({"reading": item.get("reading"), "next": item.get("next"), "view_id": item.get("view_id"),
                          "x": x, "y": y, "yaw": self._decision_heading(observation, {"view_id": item.get("view_id"), "x": x})})
        if decision.action.name == "ADVANCE":
            yaw = self._decision_heading(observation, decision.action.arguments)
            text = str(decision.action.arguments.get("instruction") or decision.action.arguments.get("landmark") or "")
            first = items[0] if items else None
            if first is not None and first["yaw"] is not None and yaw is not None and abs(_wrap_rad(first["yaw"] - yaw)) <= math.radians(35):
                first["yaw"] = yaw
            elif yaw is not None:
                items.insert(0, {"reading": text, "next": "", "yaw": yaw, "view_id": decision.action.arguments.get("view_id")})
        self._route.set_openings(items)
        self._emit("opening_readings", {
            "readings": [{k: v for k, v in item.items()} for item in items[:3]], "listed": len(items),
        }, episode_id=episode.episode_id)

    def _opening_check(self, episode: EpisodeState) -> None:
        """Remind S2 once per reading that the opening may have been misread when the route stops progressing."""
        if not self._openings_allowed(episode):
            return
        hit = self._route.opening_doubt(int(self.config.opening_stuck_decisions), float(self.config.opening_walk_m))
        if hit is None:
            return
        self._add_feedback(episode, self._route.opening_doubt_text(hit))
        self._emit("opening_doubt", {
            **hit, "step": self._current_step(), "eval_distance_to_goal": self._diagnostic_distance(),
        }, episode_id=episode.episode_id)

    def _opening_return(self, episode: EpisodeState, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """BACKTRACK START:O2: the shortest way back over the walked path, then face reading O2."""
        route = self._route
        oid = str(arguments["_opening"])
        reading = next((item for item in route.openings if item["id"] == oid), None)
        distance_before = self._diagnostic_distance()
        self._route_expected = True
        try:
            result = self._retrace(episode, arguments["_target_xz"], "start (opening reading %s)" % oid,
                                   shortest=True, budget=int(self.config.opening_return_max_steps))
            if reading is not None and reading.get("yaw") is not None and not self.environment.is_done():
                self._turn_to_yaw(episode, float(reading["yaw"]))
        finally:
            self._route_expected = False
        self._route_position(self.environment.observe())
        switched = route.switch_opening(oid, self._current_step(), bool(result.get("reached")), float(result.get("moved_m") or 0.0))
        episode.metadata["opening_returns"] = int(episode.metadata.get("opening_returns", 0)) + 1
        views = episode.metadata.get("start_views") or {}
        if result.get("reached") and views and hasattr(self.environment, "restore_panorama"):
            self.environment.restore_panorama(views)
        episode.metadata["harness_feedback"] = (
            "OPENING READING %s: the robot %s the start (moved %.1f m) and faces reading %s: %s%s. The places of the "
            "earlier reading are an abandoned branch. Follow the instruction from its first step with this reading." % (
                oid, "is back at" if result.get("reached") else "did not fully reach", float(result.get("moved_m") or 0.0),
                oid, (reading or {}).get("reading") or "the next reading",
                " (expect %s)" % reading["next"] if reading and reading.get("next") else ""))
        self._emit("opening_switch", {
            **result, "reading": oid, "switch": switched,
            "eval_distance_before": distance_before, "eval_distance_after": self._diagnostic_distance(),
        }, episode_id=episode.episode_id)
        return result

    @staticmethod
    def _record_breadcrumb(episode: EpisodeState, xz: Optional[tuple], step: Any = None) -> None:
        if xz is None:
            return
        crumbs = episode.metadata.setdefault("breadcrumbs", [])
        if crumbs and math.hypot(xz[0] - crumbs[-1][0], xz[1] - crumbs[-1][1]) < _BREADCRUMB_SPACING_M:
            return
        crumbs.append([float(xz[0]), float(xz[1]), int(step or 0)])

    def _backtrack_target(self, episode: EpisodeState, observation: Any) -> Optional[tuple]:
        """A recent decision place at least 2 m away, else the start; places that could not be reached are skipped."""
        here = self._observation_xz(observation)
        if here is None:
            return None
        blocked = list(episode.metadata.get("unreachable_backtrack") or [])

        def usable(point: Any, min_m: float) -> bool:
            return (
                point is not None and math.hypot(point[0] - here[0], point[1] - here[1]) >= min_m
                and all(math.hypot(point[0] - b[0], point[1] - b[1]) > _BACKTRACK_BLOCK_RADIUS_M for b in blocked)
            )

        for point in reversed(list(episode.metadata.get("decision_poses") or [])):
            if usable(point, 2.0):
                return float(point[0]), float(point[1]), "decision_point"
        crumbs = episode.metadata.get("breadcrumbs") or []
        if crumbs and usable(crumbs[0], 1.0):
            return float(crumbs[0][0]), float(crumbs[0][1]), "start"
        return None

    def _retrace(self, episode: EpisodeState, target: List[float], kind: str, shortest: bool = False,
                 budget: Optional[int] = None) -> Dict[str, Any]:
        """Retrace the breadcrumb trail toward ``target`` in short geometric hops along ground already walked; with
        ``shortest``, the shortest way over the walked path (loops cut where the trail crosses itself)."""
        crumbs = [tuple(item[:2]) for item in episode.metadata.get("breadcrumbs") or []]
        goal = (float(target[0]), float(target[1]))
        here0 = self._observation_xz(self.environment.observe())
        if crumbs and shortest and here0 is not None:
            path = crumb_path(crumbs, here0, goal) + [goal]
        elif crumbs:
            nearest = min(range(len(crumbs)), key=lambda i: math.hypot(crumbs[i][0] - goal[0], crumbs[i][1] - goal[1]))
            path = list(reversed(crumbs[nearest:])) + [goal]
        else:
            path = [goal]
        start = self._current_step()
        budget = int(self.config.backtrack_max_steps if budget is None else budget)
        reached, segments, moved_total = self._drive_path(episode, path, goal, start, budget)
        result = {
            "target": [goal[0], goal[1]], "kind": kind, "reached": reached, "segments": segments,
            "moved_m": moved_total, "steps": self._current_step() - start,
        }
        episode.metadata["backtrack_count"] = int(episode.metadata.get("backtrack_count", 0)) + 1
        if not reached and moved_total < _BACKTRACK_NO_MOTION_M:
            episode.metadata.setdefault("unreachable_backtrack", []).append([goal[0], goal[1]])
            result["unreachable"] = True
        episode.metadata["harness_feedback"] = (
            "BACKTRACK %s the %s (moved %.1f m). The current image shows the place you returned to; "
            "choose the next landmark from here and avoid the branch that failed."
            % ("reached" if reached else "did not fully reach", kind.replace("_", " "), moved_total)
        )
        self._emit("backtrack", result, episode_id=episode.episode_id)
        return result

    def _drive_path(self, episode: EpisodeState, path: List[Tuple[float, float]], goal: Tuple[float, float],
                    start: int, budget: int) -> Tuple[bool, int, float]:
        """Hop along ``path`` toward ``goal`` with short geometric segments until it is reached, the step budget (counted
        from ``start``) is spent, or two hops in a row do not move.  Returns (reached, segments, metres moved)."""
        here = self._observation_xz(self.environment.observe())
        stalls = segments = 0
        moved_total = 0.0
        reached = False
        while not self.environment.is_done() and here is not None:
            if math.hypot(here[0] - goal[0], here[1] - goal[1]) <= _BACKTRACK_TOLERANCE_M:
                reached = True
                break
            spent = self._current_step() - start
            if spent >= budget or self._budget_spent():
                break
            index = min(range(len(path)), key=lambda i: math.hypot(path[i][0] - here[0], path[i][1] - here[1]))
            hop = path[index]
            for candidate in path[index:]:
                if math.hypot(candidate[0] - here[0], candidate[1] - here[1]) <= _BACKTRACK_HOP_M:
                    hop = candidate
            if math.hypot(hop[0] - here[0], hop[1] - here[1]) < 0.3 and index + 1 < len(path):
                hop = path[index + 1]
            segment, outcome = self._execute_segment(episode, ActionCall("GO_TO_POINT", {
                "_target_world": [hop[0], hop[1]],
                "_max_steps": max(1, min(15, budget - spent)),
                "_max_translation_m": _BACKTRACK_HOP_M,
            }))
            segments += 1
            moved = max(0.0, float(outcome.displacement or 0.0))
            moved_total += moved
            stalls = stalls + 1 if moved < 0.1 else 0
            if stalls >= 2 or not getattr(segment, "steps", None):
                break
            here = self._observation_xz(self.environment.observe())
        return reached, segments, moved_total

    def _turn_to_yaw(self, episode: EpisodeState, yaw: float) -> None:
        pose = getattr(self.environment.observe(), "pose", None)
        if pose is None:
            return
        delta = (math.degrees(yaw - float(pose.yaw)) + 180.0) % 360.0 - 180.0
        turns = ["TURN_LEFT" if delta > 0 else "TURN_RIGHT"] * int(round(abs(delta) / 30.0))
        for turn in turns:
            if self.environment.is_done() or self._budget_spent():
                return
            self._execute_segment(episode, ActionCall(turn))

    # ------------------------------------------------------------------ safeguards

    def _frontier_view(self, episode: EpisodeState, observation: Any) -> Optional[str]:
        """The attached panorama view with the most open floor that is not a direction already failed here."""
        views = getattr(self.environment, "view_observations", {}) or {}
        local, _ = self._place_matches(episode, observation, None)
        failed_yaws = [item.get("yaw") for item in local if isinstance(item.get("yaw"), (int, float))]

        def pick(skip_failed: bool) -> Optional[str]:
            best, best_score = None, _FRONTIER_MIN_CLEARANCE_M
            for view_id, view in views.items():
                yaw = getattr(getattr(view, "pose", None), "yaw", None)
                if skip_failed and yaw is not None and any(
                    abs((yaw - failed + math.pi) % (2 * math.pi) - math.pi) < math.radians(45) for failed in failed_yaws
                ):
                    continue
                clearance = ((getattr(view, "metadata", None) or {}).get("floor_clearance_m") or {}).get("center")
                score = float(clearance) if isinstance(clearance, (int, float)) else 0.0
                if score >= best_score:
                    best, best_score = str(view_id), score
            return best

        return pick(True) or pick(False)

    def _frontier_move(self, episode: EpisodeState) -> Dict[str, Any]:
        """Turn to the most open panorama view and walk 0.75-2 m along its floor."""
        observation = self.environment.observe()
        view_id = self._frontier_view(episode, observation)
        result: Dict[str, Any] = {"view_id": view_id, "moved_m": 0.0}
        if view_id is None:
            result["reason"] = "no_view"
        else:
            view_pose = getattr((getattr(self.environment, "view_observations", {}) or {}).get(view_id), "pose", None)
            if view_pose is not None:
                result["heading"] = float(view_pose.yaw)
            turn_failed = False
            for turn in self._view_turns(view_id):
                if self.environment.is_done():
                    turn_failed = True
                    result["reason"] = "environment_done"
                    break
                segment, _ = self._execute_segment(episode, ActionCall(turn))
                execution = dict(getattr(segment, "metadata", None) or {})
                if execution.get("policy_halt") or not getattr(segment, "success", True):
                    turn_failed = True
                    result.update(reason=str(execution.get("reason") or segment.termination), reached=False)
                    break
            current = self.environment.observe()
            shape = getattr(getattr(current, "rgb", None), "shape", None) or getattr(getattr(current, "depth", None), "shape", None)
            height, width = (int(shape[0]), int(shape[1])) if shape else (480, 640)
            here = self._observation_xz(current)
            point = None
            for fraction in (() if turn_failed else (0.62, 0.68, 0.74, 0.8, 0.86, 0.92)):
                candidate = self._project_pixel(current, {"view_id": "current", "x": width // 2, "y": int(height * fraction)})
                if candidate is None or here is None:
                    continue
                distance = math.hypot(candidate[0] - here[0], candidate[1] - here[1])
                if _FRONTIER_MIN_M <= distance <= _FRONTIER_MAX_M:
                    point = candidate
                    break
            if point is None:
                result.setdefault("reason", "no_floor_point")
            else:
                segment, outcome = self._execute_segment(episode, ActionCall("GO_TO_POINT", {
                    "_target_world": list(point), "_max_steps": 12, "_max_translation_m": _FRONTIER_MAX_M,
                }))
                execution = dict(getattr(segment, "metadata", None) or {})
                reached = bool(execution.get("reached", getattr(segment, "termination", None) == "target_reached"))
                result.update({"reason": "reached" if reached else str(execution.get("reason") or segment.termination),
                               "reached": reached, "blocked": bool(execution.get("blocked") or
                                                                     getattr(segment, "termination", None) == "stuck"),
                               "target": list(point), "moved_m": max(0.0, float(outcome.displacement or 0.0)),
                               "walked_m": execution.get("walked_m"), "termination": segment.termination})
        episode.metadata["harness_feedback"] = (
            "The harness tried the most open direction%s. Net displacement %.2f m; result=%s; local target reached=%s. "
            "Displacement alone does not mean the robot escaped the obstacle. Re-read the current image before choosing."
            % ("" if view_id is None else " (view %s)" % view_id, result["moved_m"], result["reason"],
               bool(result.get("reached")))
        )
        if not result.get("reached"):
            here = self._observation_xz(self.environment.observe())
            if here is not None:
                episode.metadata.setdefault("frontier_failed_xz", []).append([float(here[0]), float(here[1])])
            start = self._observation_xz(observation)
            if start is not None:
                episode.metadata.setdefault("frontier_failed_xz", []).append([float(start[0]), float(start[1])])
        self._emit("frontier_move", result, episode_id=episode.episode_id)
        return result

    def _frontier_failed_here(self, episode: EpisodeState, observation: Any) -> bool:
        here = self._observation_xz(observation)
        return here is not None and any(
            math.hypot(here[0] - x, here[1] - z) <= _FRONTIER_FAILED_RADIUS_M
            for x, z in episode.metadata.get("frontier_failed_xz") or []
        )

    def _stall_safeguard(self, episode: EpisodeState, observation: Any) -> Optional[str]:
        """Decisions that leave the environment step unchanged (a SURVEY served from the panorama cache, an ADVANCE that
        cannot start, a retried repeat) could loop until the decision limit.  After _STALL_DECISIONS such decisions
        the harness forces a physical change: a 90-degree turn twice, then a backtrack, and a STOP at the place once
        all of that has not helped.  Returns "moved", "stopped" or None."""
        meta = episode.metadata
        step = int(getattr(observation, "step", 0) or 0)
        if step != meta.get("stall_step"):
            meta["stall_step"], meta["stall_decisions"] = step, 0
            return None
        meta["stall_decisions"] = int(meta.get("stall_decisions", 0)) + 1
        if meta["stall_decisions"] < _STALL_DECISIONS:
            return None
        meta["stall_decisions"] = 0
        here = self._observation_xz(observation)
        place = meta.get("stall_place")
        if place is None or here is None or math.hypot(here[0] - place[0], here[1] - place[1]) > _STALL_PLACE_M:
            meta["stall_place"] = None if here is None else [float(here[0]), float(here[1])]
            meta["stall_escapes"] = 0
        escapes = int(meta.get("stall_escapes", 0)) + 1
        meta["stall_escapes"] = escapes
        target = None
        if escapes >= _STALL_MAX_ESCAPES:
            action = "stop"
        elif escapes == _STALL_MAX_ESCAPES - 1:
            target = self._backtrack_target(episode, observation)
            action = "backtrack" if target is not None else "turn"
        else:
            action = "turn"
        self._emit("stall_break", {
            "step": step, "escape": escapes, "action": action, "place": meta.get("stall_place"),
        }, episode_id=episode.episode_id)
        if action == "stop":
            self._stop_at_budget(episode, reason="stalled")
            return "stopped"
        if action == "backtrack":
            self._retrace(episode, [target[0], target[1]], "stall")
            done = "went back along the walked path"
        else:
            for _ in range(_STALL_TURNS):
                if self.environment.is_done():
                    break
                self._execute_segment(episode, ActionCall("TURN_LEFT"))
            done = "turned the robot 90 degrees to the left"
        self._add_feedback(episode, (
            "The robot had not moved for %d decisions, so the harness %s. Re-read the current image before choosing."
            % (_STALL_DECISIONS, done)
        ))
        return "moved"

    def _current_step(self) -> int:
        for name in ("_step_index", "step_index"):
            value = getattr(self.environment, name, None)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
        return int(getattr(self.environment.observe(), "step", 0) or 0)

    def _step_allowance(self) -> Optional[int]:
        """Steps that may still be spent before the reserve kept for a committed STOP; None when uncapped."""
        if not self.max_episode_steps:
            return None
        return self.max_episode_steps - self._current_step() - _STOP_RESERVE_STEPS

    def _budget_spent(self) -> bool:
        allowance = self._step_allowance()
        return allowance is not None and allowance <= 0

    def _stop_at_budget(self, episode: EpisodeState, reason: str = "step_cap") -> bool:
        """STOP in place when the step budget (or, with another reason, the decision budget or a stall) is spent."""
        if episode.done or self.environment.is_done():
            return False
        if reason == "step_cap" and not self._budget_spent():
            return False
        observation = self.environment.observe()
        xz = self._observation_xz(observation)
        self._execute_segment(episode, ActionCall("STOP"))
        episode.done = True
        episode.metadata["budget_stop"] = {
            "reason": reason, "step": getattr(observation, "step", None),
            "xz": None if xz is None else [float(xz[0]), float(xz[1])],
        }
        self._emit("budget_stop", dict(episode.metadata["budget_stop"]), episode_id=episode.episode_id)
        return True

    # ------------------------------------------------------------------ execution and geometry

    def _execute_segment(self, episode: EpisodeState, action: ActionCall) -> Tuple[ExecutionSegment, SegmentOutcome]:
        allowance = self._step_allowance()
        if allowance is not None and action.name != "STOP":
            needed = _SCAN_STEPS if action.name == "SCAN_PANORAMA" else 1
            if allowance < needed:
                segment = ExecutionSegment("skipped-%s" % action.name.lower(), action, [], "step_cap", False, {
                    "displacement": 0.0, "collision_count": 0, "skipped": "step_cap",
                })
                outcome = segment_outcome(segment)
                episode.last_segment, episode.last_outcome = segment, outcome
                return segment, outcome
            if action.name == "GO_TO_POINT":
                arguments = dict(action.arguments or {})
                arguments["_max_steps"] = max(1, min(int(arguments.get("_max_steps") or 30), allowance))
                action = ActionCall(action.name, arguments)
        segment = self.executor.execute(action, self.environment, episode)
        episode.segment_count += 1
        episode.environment_step += len(segment.steps)
        outcome = segment_outcome(segment)
        episode.last_segment, episode.last_outcome = segment, outcome
        if (outcome.displacement or 0.0) > 0.0:
            episode.metadata["travelled_m"] = float(episode.metadata.get("travelled_m") or 0.0) + float(outcome.displacement)
        decision_id = episode.metadata.get("active_decision_id")
        for step in segment.steps:
            self._record_step(step, segment.segment_id, decision_id, episode)
        if segment.termination in _FAILED_TERMINATIONS:
            self._emit("execution_failure", {
                "action": action.name, "termination": segment.termination, "metadata": dict(segment.metadata),
            }, episode_id=episode.episode_id, decision_id=decision_id, segment_id=segment.segment_id)
        last = segment.steps[-1] if segment.steps else None
        after = getattr(last, "observation_after", None)
        self._record_breadcrumb(episode, self._observation_xz(after) if after is not None else None, getattr(after, "step", None))
        for item in segment.steps:
            self._route_position(getattr(item, "observation_after", None))
        return segment, outcome

    @staticmethod
    def _observation_xz(observation: Any) -> Optional[tuple]:
        pose = getattr(observation, "pose", None)
        if pose is None:
            return None
        try:
            x, z = float(pose.x), float(pose.z)
        except (TypeError, ValueError, AttributeError):
            return None
        if not math.isfinite(x) or not math.isfinite(z):
            return None
        return x, z

    def _valid_s2_pixel(self, arguments: Any) -> Optional[Dict[str, Any]]:
        """Keep an S2 pixel only when it is an in-bounds integer point in an image S2 could see."""
        arguments = dict(arguments or {})
        x, y = arguments.get("x"), arguments.get("y")
        if isinstance(x, bool) or isinstance(y, bool) or not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            return None
        view_id = str(arguments.get("view_id") or "current")
        if view_id == "current":
            image = getattr(self.environment.observe(), "rgb", None)
        else:
            view = (getattr(self.environment, "view_observations", {}) or {}).get(view_id)
            if view is None:
                return None
            image = getattr(view, "rgb", None)
        shape = getattr(image, "shape", None)
        height, width = (int(shape[0]), int(shape[1])) if shape else (480, 640)
        if not (0 <= x < width and 0 <= y < height):
            return None
        return {"view_id": view_id, "x": int(round(x)), "y": int(round(y))}

    def _project_pixel(self, observation: Any, args: Dict[str, Any], strict: bool = False) -> Optional[List[float]]:
        """World (x, z) of the floor seen at a pixel of ``observation``, from its depth."""
        measurement = pixel_measurement(observation, getattr(self.environment, "config", None), args.get("x"), args.get("y"), strict=strict)
        return None if measurement is None else [float(value) for value in measurement["target_world"]]

    def _decision_heading(self, observation: Any, arguments: Any) -> Optional[float]:
        """World yaw of the direction S2 chose: its view's capture heading plus the pixel column offset."""
        arguments = dict(arguments or {})
        view_id = str(arguments.get("view_id") or "current")
        view = observation if view_id == "current" else (getattr(self.environment, "view_observations", {}) or {}).get(view_id)
        pose = getattr(view, "pose", None) or getattr(observation, "pose", None)
        if pose is None:
            return None
        shape = getattr(getattr(view, "rgb", None), "shape", None)
        return float(pose.yaw) + pixel_bearing_rad(arguments.get("x"), int(shape[1]) if shape else 640)

    def _view_turns(self, view_id: Any) -> List[str]:
        view = (getattr(self.environment, "view_observations", {}) or {}).get(str(view_id or ""))
        if view is None:
            return []
        heading = view_heading_deg(view, getattr(self.environment.observe(), "pose", None)) or 0.0
        count = int(round(abs(heading) / 30.0))
        return ["TURN_LEFT" if heading > 0 else "TURN_RIGHT"] * count

    # ------------------------------------------------------------------ logging

    @staticmethod
    def _add_feedback(episode: EpisodeState, text: str) -> None:
        existing = episode.metadata.get("harness_feedback")
        episode.metadata["harness_feedback"] = (str(existing) + " " + text) if existing else text

    def _diagnostic_distance(self) -> Optional[float]:
        """Evaluation-only geodesic distance for logs; never read by the agent."""
        try:
            value = (self.environment.get_metrics() or {}).get("distance_to_goal")
            return None if value is None else float(value)
        except Exception:
            return None

    def _emit(self, event_type: str, payload: Dict[str, Any], **ids: Any) -> None:
        if self.event_logger is None or not hasattr(self.event_logger, "emit"):
            return
        self.event_logger.emit(Event(event_type=event_type, component="harness", payload=payload, **ids))

    def _record_step(self, step: Any, segment_id: str, decision_id: Optional[str], episode: EpisodeState) -> None:
        if self.event_logger is None or not hasattr(self.event_logger, "record_trajectory"):
            return
        before = step.observation_before
        after = step.observation_after

        def pose_dict(obs: Any) -> Dict[str, Any]:
            pose = getattr(obs, "pose", None)
            return {"x": pose.x, "z": pose.z, "yaw": pose.yaw} if pose is not None else {}

        self.event_logger.record_trajectory({
            "episode_id": episode.episode_id,
            "decision_id": decision_id,
            "segment_id": segment_id,
            "step_id": step.index,
            "environment_step_before": getattr(before, "step", None),
            "environment_step_after": getattr(after, "step", None),
            "action": step.action.name,
            "arguments": step.action.arguments,
            "pose_before": pose_dict(before),
            "pose_after": pose_dict(after),
            "collided": bool(step.collided),
        })

    @staticmethod
    def _decision_payload(decision: Decision) -> Dict[str, Any]:
        return {
            "action": {"name": decision.action.name, "arguments": decision.action.arguments},
            "reason": decision.reason,
            "task_progress": decision.task_progress,
            "progress_stage": decision.progress_stage,
            "visual_evidence": decision.visual_evidence,
            "source": decision.source,
            "validation_errors": decision.validation_errors,
        }

    def _log_decision(self, decision_id: str, observation: Observation, decision: Decision,
                      panoramas: List[Dict[str, Any]], available: List[str]) -> None:
        if not hasattr(self.event_logger, "write_decision"):
            return
        last_call = getattr(self.system2, "last_call", {}) or {}
        prompt_text = str(last_call.get("prompt", "") or "")
        self.event_logger.write_decision(decision_id, {
            "schema_version": 1,
            "decision_id": decision_id,
            "prompt": prompt_text,
            "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
            "observation_assets": dict(observation.assets),
            "decision": self._decision_payload(decision),
            "raw_response": decision.raw_response,
            "validation_errors": list(decision.validation_errors),
            "vlm_call": last_call,
            "memory_ids": [item["item_id"] for item in panoramas],
            "available_actions": list(available),
        })
